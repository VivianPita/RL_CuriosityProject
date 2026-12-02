"""Technical health check of the runs (no plots, no statistics): run it between two sessions.

For every run folder under ``--runs-root`` (default: runs/core, runs/noisy, runs/pixels) it checks that

* progress.csv has strictly consecutive updates (1, 2, 3, ...) with no duplicates or gaps,
  also across pauses and resumes, and global_step == update * num_envs * num_steps;
* a finished run (done.json) has exactly total_steps // (num_envs * num_steps) rows and model.pt;
* a paused run has checkpoint.pt and has not gone past its total;
* stdout.log has no Python error (Traceback) and the PAUSED / resumed lines match;
* the training losses are finite (no NaN or inf).

It also reads the last "session over" line of final_log.txt. It prints OK or every problem found,
and exits with code 1 if there is at least one problem.

    python -m curiosity.check_runs
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys

LOSS_COLS = ("pg_loss", "v_loss", "entropy", "approx_kl")
DEFAULT_ROOTS = ("runs/core", "runs/noisy", "runs/pixels")


def check_run(run_dir: str) -> tuple[str, list[str]]:
    """Return (state, problems) for one run folder. state: finished / paused / not finished."""
    problems: list[str] = []
    cfg_path = os.path.join(run_dir, "config.json")
    if not os.path.exists(cfg_path):
        return "no config", ["config.json missing (run never started properly)"]
    with open(cfg_path) as f:
        cfg = json.load(f)
    batch = int(cfg["num_envs"]) * int(cfg["num_steps"])
    n_updates = max(1, int(cfg["total_steps"]) // batch)
    done = os.path.exists(os.path.join(run_dir, "done.json"))
    ckpt = os.path.exists(os.path.join(run_dir, "checkpoint.pt"))
    state = "finished" if done else "paused" if ckpt else "not finished"

    rows = []
    csv_path = os.path.join(run_dir, "progress.csv")
    if os.path.exists(csv_path):
        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))
    if not rows:
        problems.append("progress.csv missing or empty")
    else:
        updates = []
        for i, r in enumerate(rows):
            try:
                u, g = int(float(r["update"])), int(float(r["global_step"]))
            except (TypeError, ValueError, KeyError):
                problems.append(f"progress.csv row {i + 2} is unreadable (cut-off line?)")
                break
            updates.append(u)
            if g != u * batch:
                problems.append(f"update {u}: global_step {g} != {u * batch}")
                break
        for i in range(1, len(updates)):
            if updates[i] != updates[i - 1] + 1:
                kind = "repeated" if updates[i] <= updates[i - 1] else "missing"
                problems.append(f"updates {kind} after update {updates[i - 1]} (next is {updates[i]})")
                break
        if updates and updates[0] != 1:
            problems.append(f"progress.csv starts at update {updates[0]} instead of 1")
        if done and len(rows) != n_updates:
            problems.append(f"finished with {len(rows)} updates instead of {n_updates}")
        if updates and updates[-1] > n_updates:
            problems.append(f"went past the planned total ({updates[-1]} > {n_updates} updates)")
        for col in LOSS_COLS:
            bad = [r.get(col) for r in rows if r.get(col) not in (None, "")
                   and not math.isfinite(float(r[col]))]
            if bad:
                problems.append(f"{col} has {len(bad)} NaN/inf values")

    if done and not os.path.exists(os.path.join(run_dir, "model.pt")):
        problems.append("done.json present but model.pt missing")
    log_path = os.path.join(run_dir, "stdout.log")
    if os.path.exists(log_path):
        with open(log_path, errors="replace") as f:
            log = f.read()
        if "Traceback" in log:
            problems.append("stdout.log contains a Python error (Traceback)")
        n_paused = len(re.findall(r"^PAUSED ", log, re.M))
        n_resumed = len(re.findall(r"^resumed ", log, re.M))
        expected_resumes = n_paused if done else n_paused - 1 if ckpt else None
        if expected_resumes is not None and n_resumed != expected_resumes:
            problems.append(f"{n_paused} pauses but {n_resumed} resumes in stdout.log")
    else:
        problems.append("stdout.log missing")
    if state == "not finished":
        problems.append("neither done.json nor checkpoint.pt: the run was interrupted without saving "
                        "(or a session is running right now) - it will restart from zero next session")
    return state, problems


def last_session(log_path: str) -> str | None:
    if not os.path.exists(log_path):
        return None
    over = progress = None
    with open(log_path, errors="replace") as f:
        for line in f:
            if line.startswith("session over:"):
                over = line.strip()
            elif line.startswith("PROGRESS:"):
                progress = line.strip()
    return " | ".join(x for x in (over, progress) if x) or None


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs-root", nargs="+", default=list(DEFAULT_ROOTS))
    p.add_argument("--log", default="final_log.txt")
    args = p.parse_args(argv)

    counts = {"finished": 0, "paused": 0, "not finished": 0, "no config": 0}
    bad: list[tuple[str, list[str]]] = []
    for root in args.runs_root:
        if not os.path.isdir(root):
            continue
        for name in sorted(os.listdir(root)):
            run_dir = os.path.join(root, name)
            if not os.path.isdir(run_dir):
                continue
            state, problems = check_run(run_dir)
            counts[state] += 1
            if problems:
                bad.append((run_dir, problems))

    session = last_session(args.log)
    failed_session = bool(session and re.search(r"[1-9]\d* failed", session))
    print("=" * 70)
    print(f"Run controllate: {sum(counts.values())}  (finite {counts['finished']}, "
          f"in pausa {counts['paused']}, non finite {counts['not finished'] + counts['no config']})")
    if session:
        print(f"Ultima sessione: {session}")
    print("=" * 70)
    if not bad and not failed_session:
        print("OK - nessun problema trovato.")
        return 0
    if failed_session:
        print("PROBLEMA: l'ultima sessione ha delle run fallite (cerca FAILED in final_log.txt).")
    for run_dir, problems in bad:
        print(f"\nPROBLEMA in {run_dir}:")
        for pr in problems:
            print(f"  - {pr}")
    print("\nCopia questo testo e mandalo a Claude prima di lanciare la prossima sessione.")
    return 1


if __name__ == "__main__":
    sys.exit(main())

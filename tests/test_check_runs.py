"""The run health check accepts good runs and reports broken ones."""
import json
import os

from curiosity import check_runs


def make_run(root, name, n_rows, total_updates, done=True, ckpt=False, log="", rows=None):
    d = os.path.join(root, name)
    os.makedirs(d)
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump({"num_envs": 2, "num_steps": 4, "total_steps": total_updates * 8}, f)
    updates = rows if rows is not None else list(range(1, n_rows + 1))
    with open(os.path.join(d, "progress.csv"), "w") as f:
        f.write("update,global_step,pg_loss,v_loss,entropy,approx_kl\n")
        for u in updates:
            f.write(f"{u},{u * 8},0.1,0.2,1.0,0.01\n")
    with open(os.path.join(d, "stdout.log"), "w") as f:
        f.write(log)
    if done:
        for fn in ("done.json", "model.pt"):
            open(os.path.join(d, fn), "w").close()
    if ckpt:
        open(os.path.join(d, "checkpoint.pt"), "w").close()
    return d


def test_good_runs(tmp_path):
    make_run(tmp_path, "a", 5, 5)
    make_run(tmp_path, "b", 5, 5, log="PAUSED x\nresumed x\n")
    make_run(tmp_path, "c", 3, 5, done=False, ckpt=True, log="PAUSED x\n")
    for name in "abc":
        assert check_runs.check_run(str(tmp_path / name))[1] == []
    assert check_runs.main(["--runs-root", str(tmp_path), "--log", str(tmp_path / "none.txt")]) == 0


def test_broken_runs(tmp_path):
    dup = make_run(tmp_path, "dup", 0, 5, rows=[1, 2, 3, 3, 4, 5])
    short = make_run(tmp_path, "short", 4, 5)
    crash = make_run(tmp_path, "crash", 2, 5, done=False, log="Traceback (most recent call last)\n")
    assert any("repeated" in p for p in check_runs.check_run(dup)[1])
    assert any("instead of 5" in p for p in check_runs.check_run(short)[1])
    problems = check_runs.check_run(crash)[1]
    assert any("Traceback" in p for p in problems) and any("checkpoint" in p for p in problems)
    assert check_runs.main(["--runs-root", str(tmp_path), "--log", str(tmp_path / "none.txt")]) == 1


def test_failed_session_in_log(tmp_path):
    make_run(tmp_path, "a", 5, 5)
    log = tmp_path / "final_log.txt"
    log.write_text("session over: 3 runs finished, 1 paused, 0 not started, 2 failed runs\nPROGRESS: 3/95\n")
    assert check_runs.main(["--runs-root", str(tmp_path), "--log", str(log)]) == 1
    log.write_text("session over: 3 runs finished, 1 paused, 0 not started, 0 failed runs\nPROGRESS: 3/95\n")
    assert check_runs.main(["--runs-root", str(tmp_path), "--log", str(log)]) == 0

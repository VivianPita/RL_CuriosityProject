# Il progetto spiegato da zero

Materiale di studio per il gruppo: cosa fa il progetto, da dove vengono i metodi e perché li confrontiamo.
Utile anche per preparare le domande di teoria della demo. Per i risultati e le decisioni prese vedi
[PROJECT_LOG.md](PROJECT_LOG.md); per i passi seguiti vedi [ROADMAP.md](ROADMAP.md).

---

## 1. Il problema: imparare quando la ricompensa arriva quasi mai

Nel reinforcement learning un **agente** agisce in un **ambiente** e riceve una **ricompensa** quando fa la
cosa giusta; imparare significa scoprire quali azioni portano più ricompensa.

Il problema nasce quando la ricompensa è **sparsa**, cioè arriva solo alla fine di una lunga sequenza di azioni
corrette. In DoorKey l'agente deve trovare la chiave, prenderla, raggiungere la porta, aprirla e arrivare
all'uscita: solo allora riceve un premio. Muovendosi a caso, completare tutta la sequenza è rarissimo. Finché
non succede almeno una volta, l'agente non riceve nessun segnale e non ha niente da cui imparare.

È il problema dell'**esplorazione**: come convincere l'agente a provare cose nuove quando l'ambiente non gli dà
nessun incoraggiamento.

## 2. Gli ambienti: MiniGrid

MiniGrid è una raccolta di piccoli mondi a griglia. L'agente è un triangolo rosso che vede solo un riquadro 7×7
davanti a sé (vista **egocentrica**) e ha 7 azioni: girare a sinistra, girare a destra, avanzare, raccogliere,
lasciare, usare (per esempio aprire una porta) e "fatto". Le mappe cambiano a ogni episodio, quindi l'agente non
può memorizzare un percorso.

Nel progetto ci sono tre compiti, in ordine di difficoltà:

| Ambiente | Cosa deve fare l'agente |
|----------|-------------------------|
| **DoorKey-8x8** | trovare la chiave, aprire la porta, raggiungere l'uscita |
| **MultiRoom-N4-S5** | attraversare 6 stanze collegate da 5 porte (il nome dice "N4", ma questa versione ne genera 6) |
| **KeyCorridorS3R3** | trovare la chiave nascosta in una stanza laterale e raggiungere l'obiettivo dietro una porta chiusa altrove |

Nel codice le osservazioni sono immagini RGB 56×56 (7×7 caselle da 8 pixel).

## 3. PPO: l'algoritmo che impara

**PPO** (*Proximal Policy Optimization*, Schulman et al., OpenAI, 2017) è l'algoritmo di apprendimento, ed è
**lo stesso in tutti gli esperimenti**. È un metodo *policy gradient* di tipo actor-critic:

* l'**actor** è una rete che, data l'osservazione, dà le probabilità di ogni azione;
* il **critic** è una rete che stima quanta ricompensa ci si aspetta da quella situazione.

Dopo ogni giro di esperienza PPO rende più probabili le azioni andate meglio del previsto (il *vantaggio*,
calcolato con GAE), ma limita quanto la policy può cambiare in un colpo solo (il *clipping*, da cui il nome
"proximal"). Questo lo rende stabile.

**PPO senza bonus** è il riferimento del progetto: mostra cosa succede senza nessun aiuto all'esplorazione.
Nel nostro codice PPO ha **due critic** (due "value head"): uno per la ricompensa dell'ambiente e uno per il
bonus di curiosità, come nel paper di RND.

## 4. L'idea centrale: la curiosità come ricompensa interna

Se l'ambiente non premia, premiamo noi l'agente quando incontra qualcosa di **nuovo**:

> ricompensa totale = ricompensa dell'ambiente + coefficiente × **bonus di curiosità**

Il bonus spinge l'agente verso zone mai viste. Prima o poi trova anche la ricompensa vera e da lì impara il
compito. Si parla di **motivazione intrinseca**: il premio viene dall'agente stesso, non dall'ambiente.

Il **coefficiente** stabilisce quanto pesa la curiosità rispetto al compito. Se è troppo basso non serve a
niente; se è troppo alto l'agente esplora per sempre senza preoccuparsi di finire il compito. Trovare il valore
giusto è lo scopo del *pilot* (passo 4 della roadmap).

Il problema diventa: **come si misura "nuovo"?** ICM e RND danno due risposte diverse.

## 5. ICM: curiosità come sorpresa

**ICM** (*Intrinsic Curiosity Module*, Pathak, Agrawal, Efros, Darrell, UC Berkeley, ICML 2017,
[arXiv:1705.05363](https://arxiv.org/abs/1705.05363)) è **il paper da cui parte il progetto**.

* L'agente impara un **forward model**: "se sono qui e faccio questa azione, cosa vedrò dopo?".
* Se la previsione sbaglia, la situazione è sorprendente e il **bonus è alto**. Man mano che il modello impara una
  zona, quella smette di essere sorprendente e l'agente va a cercare altrove.
* **Il trucco dell'inverse model.** Prevedere i pixel è una cattiva idea, perché nel mondo ci sono cose
  imprevedibili ma irrilevanti (foglie al vento, rumore). ICM quindi non prevede i pixel ma delle **feature**,
  imparate con un secondo compito: "date due osservazioni consecutive, quale azione ho fatto?". Per rispondere
  servono solo le cose che l'agente influenza con le proprie azioni, quindi le feature ignorano il resto.
  In teoria questo rende ICM **resistente alle distrazioni**.
* Formula: bonus = ½ ‖f(φ(sₜ), aₜ) − φ(sₜ₊₁)‖², dove φ sono le feature e f il forward model.
  Loss = (1 − β)·L_inverse + β·L_forward, con β = 0,2.

**ICM-pixels** è l'ablazione prevista nella proposta (presente anche nel paper): la stessa cosa ma **senza
inverse model**, con la previsione fatta direttamente sui pixel. Confrontandola con ICM si misura quanto conta
davvero il filtro dell'inverse model, soprattutto col noisy TV.

## 6. RND: curiosità come novità

**RND** (*Random Network Distillation*, Burda, Edwards, Storkey, Klimov, OpenAI, 2018, ICLR 2019,
[arXiv:1810.12894](https://arxiv.org/abs/1810.12894)) è **il metodo di confronto**.

* C'è una rete **casuale e fissa**, mai addestrata (*target*), e una seconda rete che impara a imitarne l'output
  (*predictor*).
* Sulle osservazioni viste spesso l'imitazione è buona e l'errore è basso; su quelle mai viste l'errore è alto,
  e quell'errore è il **bonus**.
* Non modella come funziona il mondo: misura solo "quanto ho già visto questa cosa". È più semplice di ICM ed è
  diventato famoso per i progressi su *Montezuma's Revenge*, un gioco Atari notoriamente difficile da esplorare.
* Dettagli importanti: l'immagine in ingresso viene normalizzata e il bonus viene diviso per una stima della sua
  deviazione standard, altrimenti la scala cambia troppo durante l'addestramento.

### Count (riferimento aggiuntivo, non nella proposta)

Bonus = 1/√N(s), dove N(s) è quante volte l'agente è stato nello stato s. È l'esplorazione classica basata sui
conteggi. In MiniGrid si può contare davvero perché gli stati sono discreti, quindi fa da termine di paragone:
ICM e RND sono di fatto due modi di approssimare "quanto è nuovo questo stato" quando gli stati non si possono
contare. **Il gruppo ha deciso di tenerlo negli esperimenti finali** come riferimento ideale, non come metodo
studiato: conta lo stato vero del gioco, un'informazione che gli altri metodi non hanno.

### Ruoli in sintesi

| | Ruolo | Nella proposta |
|---|-------|----------------|
| PPO senza bonus | riferimento ("il numero da battere") | sì |
| **ICM** | metodo principale (paper di partenza) | sì |
| **RND** | metodo di confronto | sì |
| ICM-pixels | ablazione di ICM | sì |
| Count | riferimento aggiuntivo | no |

## 7. La domanda del progetto: il noisy TV

*"Does Curiosity Get Distracted?"* Se la curiosità premia ciò che è imprevedibile, una fonte di **rumore casuale**
è imprevedibile per sempre: un agente curioso potrebbe fermarsi a guardarla all'infinito invece di risolvere il
compito. È il **problema del noisy TV**, descritto dagli stessi autori di RND.

Nel progetto aggiungiamo a DoorKey una "televisione": una casella della mappa, raggiungibile dall'inizio, che
mostra rumore casuale quando è nel campo visivo (modalità `local`; esistono anche `global` e `action`, vedi
README). Poi misuriamo quanto peggiora ogni metodo.

Previsione teorica:
* **ICM** dovrebbe resistere, perché l'inverse model scarta ciò che l'agente non controlla;
* **ICM-pixels e RND** dovrebbero cascarci.

È il contributo originale del progetto.

## 8. Cosa misuriamo

| Misura | Cosa dice |
|--------|-----------|
| **Tasso di successo** e ricompensa durante l'addestramento | chi impara e con quale velocità |
| **Area sotto la curva di successo** (AUC) | un solo numero che riassume velocità e risultato finale |
| **Stati distinti visitati** (per episodio e in totale) | chi esplora di più; contati sullo **stato vero** del gioco, così il rumore della TV non li gonfia |
| **Degradazione col noisy TV** = AUC con TV / AUC senza TV | quanto la distrazione danneggia ogni metodo |
| **Frazione di tempo con la TV in vista** | la misura diretta della distrazione |

Tutto su **5 seed** con intervalli di confidenza al 95%: in RL una singola run può essere fortuna (lo abbiamo
visto nella diagnosi v2, dove la stessa configurazione di PPO una volta ha risolto DoorKey e un'altra no).

## 9. Cosa abbiamo scoperto prima delle run finali

Diagnosi e pilot sono serviti a verificare i metodi e a scegliere i coefficienti. Dettagli e grafici in
[PROJECT_LOG.md](PROJECT_LOG.md).

1. Il codice funziona: test, PPO di base e analisi sono a posto.
2. **MultiRoom e KeyCorridor sono davvero difficili**: PPO da solo non li risolve in 1 milione di step. Sono gli
   ambienti giusti per mostrare cosa aggiunge la curiosità.
3. **DoorKey è al limite**: PPO da solo a volte lo risolve e a volte no, quindi servono più seed.
4. All'inizio il bonus era scalato male (troppo forte per Count, troppo debole per ICM/RND). Lo abbiamo corretto
   prima di ogni confronto.
5. **ICM si mette a girare su sé stesso.** Abbiamo provato tre velocità di apprendimento del forward model e nessuna
   lo risolve: il comportamento è riportato come risultato.
6. **RND con un'altra normalizzazione** dell'immagine (per canale invece che per pixel) migliora solo in 1 seed su 3:
   resta quella del paper.
7. **Il pilot ha scelto i coefficienti**: Count 0,003, ICM 0,05, RND 0,05. ICM-pixels usa il valore di ICM.

## 10. Stato del progetto

Tutti i passi della [ROADMAP.md](ROADMAP.md) sono conclusi: diagnosi, congelamento del codice, pilot, 95 run finali
(3 ambienti, noisy TV, ICM-pixels, 5 seed), analisi, demo, report e slide. Report e slide sono in
[`deliverables/`](deliverables).

## 11. Risultati finali: hanno senso? (6 dicembre 2026)

Dopo le 95 run finali abbiamo controllato, metodo per metodo, se i risultati sono coerenti tra loro e con la
letteratura. Dettagli e numeri completi in `docs/RESULTS_ANALYSIS.md` (in inglese).

**Due controlli dicono che l'esperimento è costruito bene.** PPO senza curiosità non risente della TV (successo
0,62 → 0,61, guarda la TV il 35% del tempo): la TV da sola non rende il compito più difficile. Il Count sui pixel,
invece, viene catturato (0/5, TV in vista l'84% del tempo): la TV è un vero distrattore per chi misura la novità
sui pixel.

| Metodo | Cosa abbiamo trovato | Coerente con la letteratura? |
|---|---|---|
| PPO | DoorKey 3/5, compiti difficili 0/5, la TV non cambia nulla | Sì |
| Count (stato vero) | il migliore su DoorKey, non risolve KeyCorridor pur esplorando moltissimo, ignora la TV | Sì |
| Count (pixel) | catturato dalla TV | Sì, è il fallimento "da manuale" |
| ICM | esplora poco e gira su se stesso (99% rotazioni su MultiRoom); con la TV inconcludente | In parte: in altri lavori su MiniGrid l'ICM risolve i compiti facili |
| ICM-pixels | non attratto dalla nostra TV | Non confrontabile: nel paper il rumore copre il 40% dell'immagine, la nostra TV il 2% |
| RND | il migliore senza TV (5/5 su MultiRoom e KeyCorridor), catturato completamente con la TV | Sì: altri lavori trovano RND vulnerabile al noisy TV in MiniGrid |

**Le prove più forti, dai replay degli agenti addestrati:**

* **RND:** con la TV riceve un bonus di circa 0,041 per passo, circa 100 volte quello dell'agente senza TV. La
  TV per lui non smette mai di essere "nuova", quindi resta lì.
* **ICM:** dopo una rotazione riceve un bonus 8–13 volte più alto che dopo un passo avanti. Per questo impara a
  girare su se stesso.

**L'unico punto debole è l'ICM**, che esplora male già senza TV. Le spiegazioni probabili, non verificate una per
una:
1. usiamo immagini a colori, non la griglia simbolica degli altri lavori, e meno passi di training;
2. abbiamo normalizzato le sue feature;
3. in una vista in prima persona girarsi cambia tutta l'immagine, quindi il modello sbaglia di più dopo le
   rotazioni.

## Glossario rapido

| Termine | Significato |
|---------|-------------|
| Episodio | una partita, dall'inizio fino al successo o allo scadere del tempo |
| Step | una singola azione dell'agente |
| Seed | il numero che fissa la casualità di una run; seed diversi = run indipendenti |
| Policy | la regola con cui l'agente sceglie le azioni (qui una rete neurale) |
| Ricompensa sparsa | ricompensa che arriva raramente, di solito solo a compito completato |
| Motivazione intrinseca | ricompensa interna (curiosità) aggiunta a quella dell'ambiente |
| Forward / inverse model | in ICM: prevedere il prossimo stato / prevedere l'azione fatta |
| Ablazione | versione di un metodo con un componente tolto, per misurarne l'utilità |
| Intervallo di confidenza 95% | intervallo che contiene il valore vero con alta probabilità, dati i seed |

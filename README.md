# Ndikimi i K në zbulimin e vjedhjes së energjisë elektrike përmes K-Means

Ky projekt analizon si ndryshon identifikimi i anomalive kur K-Means përdor vlera të ndryshme të K. Rasti studimor janë **leximet orare nga njehsorët e mençur** (smart meters) të një kompanie shpërndarëse të energjisë. Anomalitë janë **vjedhje dhe përdorim i paligjshëm i energjisë**.

**Pyetja kërkimore:** A ndikon zgjedhja e K në saktësinë dhe stabilitetin e zbulimit të anomalive?

**Detyrat:**
- Implementimi i K-Means me K = 2, 3, 4, 5, 7, 10
- Elbow Method për zgjedhjen e K
- Llogaritja e Silhouette Score
- Identifikimi i anomalive për secilën vlerë të K

---

## Struktura e projektit

```
├── kmeans_anomali.ipynb            # Notebook-u: e gjithë analiza
├── requirements.txt                # Libraritë e nevojshme
└── output/                         # Krijohet automatikisht kur ekzekutohet notebook-u
    ├── lexime_raw.csv              # Leximet orare të papërpunuara (me gabime)
    ├── klientet_raw.csv            # Regjistri i klientëve i papërpunuar (me gabime)
    ├── inspektimet.csv             # Ground truth: rezultatet e kontrolleve në terren
    ├── konsumi_ditor_clean.csv     # Dataseti pas preprocessing-ut (përdoret nga modeli)
    ├── rezultatet.csv              # Metrikat për çdo K
    ├── 0_transformimi_log.png
    ├── 1_konsumi_javes.png         # Java e një njehsori shembull për çdo grup
    ├── 2_profili_ditor.png         # Profili 24-orësh dhe konsumi kundrejt historikut
    ├── 2b_dita_nata.png            # Ku bie konsumi: natë / mëngjes / pasdite / mbrëmje
    ├── 2c_zona_bypass.png          # Bypass-i kolektiv në Zonën 5
    ├── 3_elbow.png
    ├── 4_silhouette.png
    ├── 5_klasterat_anomalite.png
    ├── 6_saktesia_sipas_K.png
    ├── 6b_alarmet_e_rreme.png      # Nga vijnë alarmet e rreme për çdo K
    ├── 7_stabiliteti.png
    └── 8_jaccard_mes_K.png
```

## Ekzekutimi

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Pastaj:
1. Hape `kmeans_anomali.ipynb` në VS Code ose Jupyter.
2. Zgjidh kernel-in `.venv`.
3. Kliko **Run All**.

Kërkohet **matplotlib ≥ 3.9** (për `tick_labels` te boxplot). Notebook-u është testuar me scikit-learn 1.8.0 dhe 1.9.1, pandas 3.0.1, 3.0.5 dhe 3.1.1, matplotlib 3.11.2 dhe numpy 2.5.5.

Ekzekutimi zgjat rreth 1 minutë. Me `SEED = 42` rezultatet dalin gjithmonë njësoj. Notebook-u e krijon vetë datasetin, ndaj nuk ka nevojë për skedarë të jashtëm.

---

## Dataseti sintetik

Dataseti simulon të dhënat e një kompanie shpërndarëse për javën **16–22 nëntor 2026**: **400 njehsorë** që dërgojnë konsumin **çdo orë**, pra **67 200 lexime**. Pas pastrimit dhe agregimit mbeten **2 782 ditë-njehsor**, prej të cilave **135 me anomali (4.9%)**.

### Sjellja normale: 4 tipe klientësh

| Tipi | Njehsorë | Konsumi tipik | Si duket dita |
|---|---|---|---|
| Shtëpi familjare | 180 | ~18 kWh/ditë | Kulm në mëngjes dhe kulm i madh në mbrëmje; natën ngrohja |
| Apartament | 120 | ~7 kWh/ditë | Kulm në mbrëmje |
| Biznes / dyqan | 70 | ~45 kWh/ditë | Punon 08–20, pothuajse zero natën |
| Punëtori / furrë | 30 | ~130 kWh/ditë | Punon 06–16 |

Përveç tyre, **6 familje janë me pushime** 2–3 ditë (15 ditë gjithsej) dhe konsumojnë shumë pak. Kjo është sjellje normale, por duket e dyshimtë.

### Anomalitë: 3 lloje

| Lloji | Ditë | Tipi | Përshkrimi |
|---|---|---|---|
| Kriptominierë | 35 | globale | 5 shtëpi me makina që punojnë 24 orë (+1–3 kW). Konsumi është ~2.5 herë mbi historikun, dhe dita bëhet "e sheshtë". |
| Vjedhje me bypass | 60 | kolektive | 15 shtëpi në **të njëjtën lagje (Zona 5)** anashkalojnë njehsorin njëherësh, **nga e enjtja**. Regjistrohet vetëm 15–35% e konsumit. |
| Aktivitet nate | 40 | kontekstuale | 10 biznese punojnë natën (22–06) në vend të ditës: 58% e konsumit bie natën, kundrejt 5% te bizneset normale. |

Skedari `inspektimet.csv` është ground truth dhe përdoret **vetëm** për vlerësim, **jo** nga modeli.

---

## Preprocessing

Dataseti krijohet qëllimisht me problemet tipike të sistemeve reale, dhe këto pastrohen hap pas hapi:

| Hapi | Problemi | Zgjidhja |
|---|---|---|
| 1 | 300 lexime dhe 8 klientë të dyfishtë | `drop_duplicates()` |
| 2 | ID e njehsorit në 4 formate (`M0042`, `m0042`, `M-0042`, `0042`) | Merret numri dhe shkruhet si `M0042` |
| 3 | Data në dy formate (`2026-11-16 14:00:00` / `16/11/2026 14:00`) | Leximi i secilit format veçmas |
| 4 | Konsumi si tekst me presje (`0,532`) dhe në dy njësi (Wh / kWh) | Konvertim në numër, Wh → kWh |
| 5 | Kode gabimi `ERR` (99) dhe konsum negativ (99) | Kthehen në vlera që mungojnë |
| 6 | 775 orë pa asnjë lexim | Rrjeta e plotë orare (400 × 168) |
| 7 | Lexime që mungojnë | ≤ 3 orë në ditë: interpolim linear; > 3 orë: hiqet dita (18 ditë-njehsor) |
| 8 | Tipi i klientit i shkruar ndryshe; 20 historikë që mungojnë | Normalizim + sinonime; mediana e tipit |
| 9 | Agregimi dhe feature engineering | 24 lexime → 5 veçori për çdo ditë-njehsor |
| 10 | Shpërndarje të shtrembëra | `log(1 + x)` për konsumin, `log(x)` për raportin me historikun |
| 11 | Shkallë të ndryshme | `StandardScaler` |

**Outlier-ët nuk hiqen**, sepse janë pikërisht anomalitë që duam të zbulojmë. Hiqen vetëm vlerat e pamundshme ose të gabuara.

**Veçoritë e modelit:**

| Veçoria | Çfarë zbulon |
|---|---|
| `konsumi_log` | sa harxhon gjithsej |
| `raporti_historik_log` | ndryshimin nga sjellja e zakonshme (bypass, kriptominierë) |
| `pjesa_nates` | konsumin natën (aktivitet nate) |
| `pjesa_mbremjes` | konsumin në mbrëmje (dallon shtëpitë nga bizneset) |
| `koef_variacionit` | sa e "sheshtë" është dita (kriptominierë) |

---

## Metodologjia

1. **Elbow Method**: kurba e inertia (WCSS) për K = 1..12, me bërrylin e gjetur automatikisht (metoda *kneedle*).
2. **K-Means** (`n_init=10`) për K = 2, 3, 4, 5, 7, 10, dhe **Silhouette Score** për secilin.
3. **Zbulimi i anomalive**: si anomali shënohen 5% e ditëve më të largëta nga centroidi i klasterit të vet.
4. **Saktësia** matet me Precision, Recall, F1 dhe ROC-AUC kundrejt inspektimeve.
5. **Stabiliteti** matet me 20 ekzekutime me nënmostra (**subsampling**: 80% e të dhënave, pa kthim): devijimi standard i F1, indeksi Jaccard i anomalive dhe ARI i klasterave. Kjo nuk është bootstrap i mirëfilltë, që merr mostër me kthim. Zgjodhëm subsampling që asnjë ditë të mos përsëritet në mostër.
6. **Testi shtesë**: a e kompenson maskimin trajtimi i klasterave të vegjël (< 5%) si të dyshimtë?

---

## Rezultatet

**Elbow Method → K = 5 · Silhouette maksimal → K = 5 · F1 maksimal → K = 3**

| K | Silhouette | F1 | ROC-AUC | Alarme të rreme | F1 std | Jaccard (stabiliteti) |
|---|---|---|---|---|---|---|
| 2 | 0.377 | 0.858 | 0.993 | 22 | 0.004 | **0.995** |
| 3 | 0.343 | **0.873** | **0.995** | **20** | 0.003 | 0.990 |
| 4 | 0.363 | 0.669 | 0.793 | 48 | **0.002** | 0.974 |
| 5 | **0.387** | 0.320 | 0.594 | 96 | 0.102 | 0.810 |
| 7 | 0.340 | 0.327 | 0.658 | 95 | 0.007 | 0.938 |
| 10 | 0.317 | 0.124 | 0.516 | 123 | 0.015 | 0.789 |

**Anomalitë e kapura sipas llojit:**

| K | Kriptominierë (35) | Bypass (60) | Aktivitet nate (40) |
|---|---|---|---|
| 2 | 35 | 43 | 40 |
| 3 | 32 | 48 | 40 |
| 4 | 35 | 57 | **0** |
| 5 | 35 | **9** | 0 |
| 7 | 35 | 10 | 0 |
| 10 | **0** | 16 | 1 |

---

## Përfundimi

**Po, zgjedhja e K ndikon fort si në saktësi, ashtu edhe në stabilitet.**

- **Saktësia.** F1 bie nga **0.87 (K = 3)** në **0.12 (K = 10)**. Mekanizmi kryesor është **maskimi**: secili lloj anomalie merr klasterin e vet te një K i caktuar, dhe pastaj nuk zbulohet më:
  - aktiviteti i natës te **K = 4**;
  - bypass-i te **K = 5**;
  - kriptominierët te **K = 10**.
- **Elbow dhe Silhouette zgjodhën të dyja K = 5**, ku F1 është vetëm 0.32. Ato matin cilësinë e grupimit, jo zbulimin e anomalive. Silhouette rritet pikërisht sepse anomalitë grupohen në klasterat e tyre.
- **Stabiliteti.** K-të e vogla (2–4) janë shumë të qëndrueshme. Cili K është më i paqëndrueshmi varet nga metrika:
  - sipas **F1 std**, **K = 5**: në 20 nënmostra F1 lëviz nga 0.30 në 0.52;
  - sipas **Jaccard** dhe **ARI**, **K = 10**: 0.79 dhe 0.84, kundrejt 0.81 dhe 0.88 te K = 5.

  Përveç kësaj, K të ndryshëm gjejnë anomali shumë të ndryshme (Jaccard K = 2 vs K = 10 = 0.13).
- **Alarmet e rreme** rriten nga 20 në 123. Ditët e pushimeve dalin alarme të rreme me çdo K.

**Rekomandime:**
- K-ja për zbulimin e anomalive nuk duhet zgjedhur vetëm me Elbow ose Silhouette.
- Klasterat e vegjël duhet të trajtohen si të dyshimtë. Me këtë rregull, F1 me K = 5 u rrit nga 0.32 në 0.68.
- Stabiliteti duhet vlerësuar me rimostrim (këtu subsampling) para se të zgjidhet K.
- Veçoritë e kontekstit (krahasimi me historikun, ora e konsumit) janë po aq të rëndësishme sa vetë K.

**Kufizimet:**
- **Grupet e anomalive janë kompakte.** Anomalitë e të njëjtit lloj u krijuan shumë të ngjashme me njëra-tjetrën: p.sh. 15 shtëpitë me bypass fillojnë të njëjtën ditë dhe kanë të njëjtin profil. Pikërisht për këtë ato mund të formojnë klasterin e tyre, pra **efekti i maskimit vjen pjesërisht nga mënyra si është ndërtuar dataseti**. Me anomali më të shpërndara, maskimi ka gjasa të jetë më i dobët.
- Dataseti është sintetik dhe mbulon vetëm një javë.
- Pragu 5% është afër përqindjes së vërtetë të anomalive (4.9%). Në praktikë kjo përqindje nuk dihet paraprakisht.

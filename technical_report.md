# Where's the next pegmatite? An open lithium prospectivity model for the southern Yilgarn Craton, Western Australia

**Santiago Puig · PolarVector Research · Version 1.0.0 · December 2026** · Live map: https://polarvector.uk/research/lithium/ · Code: https://github.com/EuroXMR/yilgarn-lithium-prospectivity

## Abstract

We build an open, reproducible lithium (LCT pegmatite) prospectivity model for about 94,500 km²
of the southern Yilgarn Craton using only open government data: GSWA's MINEDEX, 1:500 000
bedrock geology and structures and geochemistry, and Geoscience Australia's 2019 national
magnetic, gravity and radiometric grids. The area is divided into 94,516 cells of 1 km, of
which 63 contain a known lithium mine, deposit, prospect or occurrence. Models are judged by
5-fold cross-validation over 48 blocks of 50 km, so every score comes from ground the model
has not seen. A 5-layer weights-of-evidence (WofE) model places 62–63 % of hidden lithium cells
in the top 10 % of the area. Gradient boosting ranks the whole area better (ROC AUC 0.89 vs
0.85) but not the top 10 % (60 %), so on its own it does not pass a rule set before it was
run. The average of WofE and boosting does: **67 % of hidden lithium cells in the top 10 % of
ground** (95 % CI 54–82 %), ahead of the baseline in 97 % of paired block resamples. Random
cross-validation would have overstated a 31-variable model by about 13 points of capture, and
geochemistry "no sample" flags turned out to encode search effort rather than geology. Both are
documented as findings. The model, outputs and code are released under open licences.

## 1. Why this, and why open

Lithium pegmatites in the Yilgarn are a textbook mineral system: fertile, fractionated granites
release lithium-rich melts that crystallise in and near the adjacent greenstone belts, often
along structures. There are enough known sites to train and test a model. Most published
prospectivity maps cannot be checked: data, code or validation are missing. This project
publishes every step, including errors and what did not help.

## 2. Study area and data

Study area: 119.0–122.6°E, 30.5–33.0°S (Southern Cross, Forrestania, Mt Holland, Mt Marion,
Bald Hill, Londonderry). Grid: 1 km cells in GDA2020 Australian Albers (EPSG:9473).

| Layer | Source | Licence |
|---|---|---|
| Lithium sites (labels) | MINEDEX (DMIRS-001), GSWA | CC BY 4.0 |
| Interpreted bedrock geology 1:500 000 | DMIRS-016, GSWA | CC BY 4.0 |
| Linear structures 1:500 000 | DMIRS-015, GSWA | CC BY 4.0 |
| Geochemistry (8,602 samples) | DMIRS-047, GSWA | CC BY 4.0 |
| Magnetics RTP and 1VD, Bouguer gravity and 1VD, radiometrics K/Th/U | Geoscience Australia 2019 national compilations, via NCI THREDDS | CC BY 4.0 |
| Exploration report abstracts (week 4, not used by the model) | WAMEX, GSWA | CC BY 4.0 |

All data were accessed through public services (SLIP ArcGIS REST, NCI THREDDS) in December
2026. No employer or confidential data is used.

## 3. Labels

1. MINEDEX sites whose commodities include Li or Li₂O: 438 state-wide after removing
   infrastructure (plants, stockpiles, roads); 163 in the study area.
2. Graded by evidence: **A** mine or deposit (13), **B** prospect or occurrence (50), **C**
   target (21). Tier C is an exploration idea, not mineralisation, so it is excluded from both
   classes.
3. Sites closer than 2 km are merged, so the pits of one mine count once: 84 labels, 63 positive
   cells.
4. Every other cell is "not known", which is not the same as barren. This is the main source of
   bias (section 8).

## 4. Features

Following the mineral-system model (source, pathway, trap, footprint):

- **Geology (14):** distances to the granite–greenstone contact, granite, greenstone, any fault
  and major faults; greenstone and granite fraction and fault density within 5 km; host-rock
  flags (in greenstone, in granite, mafic, ultramafic, sedimentary, felsic volcanic).
- **Geophysics (11):** magnetic RTP and first vertical derivative (1VD), magnetic 1VD roughness
  within 5 km, Bouguer gravity and 1VD, radiometric K, Th, U and their ratios.
- **Geochemistry (6, not in the published model):** maximum Li, Cs, Rb, Ta, Sn and minimum K/Rb
  in samples within 5 km.

Single-feature separation (ROC AUC, 0.5 = chance): distance to contact 0.83, distance to
greenstone 0.83, greenstone fraction 0.78, mafic host 0.70, distance to fault 0.67, distance to
major fault 0.49. Magnetic roughness has a signal strength of 0.54 (AUC 0.77) and gravity 1VD
0.46.

**Errors found and fixed.** A parsing bug classed "mafic rock with minor ultramafic" as
ultramafic, which made lithium look ultramafic-hosted; after the fix the dominant rock wins and
the signal moves to mafic greenstones. Terrane identifiers were excluded because they let a model
memorise regions.

## 5. Validation design

- **Spatial blocks.** Cells are grouped into 48 blocks of 50 km. GroupKFold (5 folds, block
  order shuffled with a fixed seed) keeps whole blocks out of training. With random folds, a
  mine's neighbouring cells leak the answer.
- **Metrics on held-out cells.** ROC AUC; average precision; and **capture at k %**, the share of
  hidden lithium cells inside the top k % of the area. Capture at 10 % is the decision metric,
  because exploration budgets cover a small share of ground.
- **Uncertainty of metrics.** 95 % intervals from bootstrapping blocks (not cells), 300–500
  resamples.
- **Promotion rule (set in week 5, made concrete before the week-6 run).** A more complex model
  replaces the baseline only if it is ahead in at least 80 % of paired block resamples on both
  AUC and top-10 % capture.

## 6. Models and results

### 6.1 Baselines

| Model (block CV) | ROC AUC | Top 5 % | Top 10 % (95 % CI) | Top 10 %, random CV |
|---|---|---|---|---|
| Distance to contact only | 0.83 | 18 % | 38 % (25–54) | 38 % |
| WofE, 5 layers | 0.85 | 38 % | 63 % (45–75) | 63 % |
| Logistic, geology only (14) | 0.87 | 33 % | 57 % (43–74) | 62 % |
| Logistic, all evidence (31) | 0.83 | 38 % | 52 % (44–69) | 65 % |

WofE layers and contrasts (W+ − W−): mafic or ultramafic host 2.58, in greenstone 2.48,
magnetic roughness top quartile 2.00, within 2 km of a contact 1.81, within 2 km of a fault
0.89. The layers overlap, so the sum is a ranking, not a calibrated probability.

**Finding 1: more variables did not help.** With 63 positives, a 31-variable logistic ranks no
better than five layers.
**Finding 2: random CV flatters.** The 31-variable logistic captures 65 % under random folds and
52 % under block folds.
**Finding 3: missingness leaks search effort.** In a first run the largest logistic coefficient
was "no Rb sample within 5 km". Missing-value flags and sample counts were removed from all
published models.

### 6.2 Gradient boosting and the ensemble

Boosting: scikit-learn HistGradientBoosting, depth 3, learning rate 0.05, 250 iterations, at
least 300 cells per leaf, L2 1.0, 60 % of features per split, balanced classes. Scores are
ranked within each fold before pooling.

| Model (same folds) | ROC AUC | Top 10 % (95 % CI) | P(> WofE) AUC | P(> WofE) top 10 % |
|---|---|---|---|---|
| WofE, 5 layers | 0.85 | 62 % (44–72) | — | — |
| Boosting, geology + geophysics (25) | 0.89 | 60 % (47–80) | 1.00 | 0.57 |
| Boosting, + geochemistry median-imputed (31) | 0.88 | 65 % (51–81) | 0.95 | 0.71 |
| **Average of WofE and boosting (25)** | **0.89** | **67 % (54–82)** | **1.00** | **0.97** |

The ensemble passes the rule and is the published model. Three candidates were tested in one
run, so the winning margin carries a mild multiple-comparison optimism. WofE reads 62 % here vs
63 % in 6.1 because scores are now ranked within each fold.

### 6.3 Explanations

Mean |SHAP| (log-odds) for the boosting component: distance to contact 0.86, distance to
greenstone 0.32, greenstone within 5 km 0.12, distance to fault 0.10, magnetic 1VD 0.09,
magnetic RTP 0.08, radiometric K 0.07, distance to major fault 0.07, gravity 1VD 0.05,
magnetic roughness 0.05. Geology carries the ranking; geophysics adjusts it at the margins. The
three largest positive SHAP contributions are stored for the top 5 % of cells and shown on the
interactive map.

### 6.4 Uncertainty

Both models were refitted on 30 block-bootstrap resamples. Uncertainty is the interquartile range
of each cell's percentile: median 9.4 points over the whole area and 2.8 points in the top 10 %.
58 % of the ensemble's top-10 % cells are in the top 10 % of both components. This measures
sensitivity to which known sites are used for training. It does not measure what is unknown about
unexplored ground.

## 7. Outputs

- `prospectivity_score.tif`: percentile 0–100, EPSG:9473, 1 km, NaN = no data.
- `prospectivity_uncertainty.tif`: interquartile range of the percentile.
- `top_cells.csv`: the top 1 % of cells with coordinates, percentile, uncertainty, nearest known
  lithium site and SHAP drivers.
- Interactive map: https://polarvector.uk/research/lithium/#map-section

## 8. Limitations

1. **Search bias.** Labels mark where people explored and reported, not only where lithium is.
   Greenstone was explored more, which inflates its apparent importance. Unknown cells are
   treated as negatives.
2. **Map scale.** 1:500 000 geology misses small pegmatite-hosting units and many structures;
   1 km cells cannot resolve individual pegmatites.
3. **Few positives.** 63 cells give wide intervals; differences between the better models are
   within noise except against the single-rule baseline.
4. **Label quality.** MINEDEX location precision varies; tiers depend on reported status.
5. **Geochemistry withheld.** It carries real signal (Cs, low K/Rb) but is only measured where
   explorers went; using it fairly needs a bias-aware design (future work).
6. **Artefacts.** Out-of-fold maps show block seams; geochemical features appear as 5 km discs.

## 9. Responsible use

The map ranks ground for regional screening and teaching. It is not for investment decisions,
tenement valuation, resource claims or drill targeting. Highly ranked ground can include native
title land, Aboriginal heritage places, conservation reserves and private property; any fieldwork
requires permits, heritage surveys and consent.

## 10. Work in progress: reading the exploration archive (week 4)

19,291 WAMEX reports intersect the study area. Full abstracts were retrieved for 364 (all 164
keyword hits and 200 random controls). An extraction pipeline with Claude (structured JSON output,
Batches API, budget capped at US$5) labels what each abstract states about LCT evidence, with a
verbatim quote. Every record is tagged *AI-extracted* until a geologist verifies it. Accuracy will
be measured on 60 hand-labelled reports against a keyword baseline. No results are reported here
because the run and the hand check are not complete; the extracted evidence is not used by the
v1.0 model.

## 11. Reproducibility

`run_all.sh` rebuilds the model from the official services with pinned package versions and fixed
seeds. Checked on 12 December 2026: a clean run in an empty directory (fresh virtual environment,
all data downloaded again from GSWA and NCI) reproduced `week5_results.json`, `week6_results.json`
and `top_cells.csv` byte for byte. Code: MIT. Outputs: CC BY 4.0. Data: © State of Western Australia (GSWA) and © Commonwealth
of Australia (Geoscience Australia) 2020, CC BY 4.0.

## 12. Next steps

- Finish and publish the WAMEX extraction, with measured precision and recall.
- Positive-unlabelled learning or explicit search-effort covariates to address label bias.
- Finer geology (1:100 000 where available) and 250 m cells around the top-ranked belts.
- Extend to the Pilbara and test transfer between cratons.

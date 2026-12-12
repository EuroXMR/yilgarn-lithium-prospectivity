# Model card · Southern Yilgarn lithium prospectivity · week 6 model (December 2026)

| | |
|---|---|
| **Model** | Average of two percentile rankings: weights of evidence on 5 binary geological layers, and scikit-learn HistGradientBoosting (depth 3, 250 iterations, min 300 samples per leaf, balanced classes) on 25 geology and geophysics variables. Code: `src/model_wk5.py`, `src/model_wk6.py`. |
| **Output** | Percentile rank of each 1 km cell (EPSG:9473) within the study area (119.0–122.6°E, 30.5–33.0°S). Not a probability. File: `data/processed/prospectivity_wk6.parquet` (`score`, `uncertainty`). |
| **Training labels** | 63 positive cells from MINEDEX tiers A (mine/deposit) and B (prospect/occurrence), merged within 2 km. Tier C targets excluded from both classes. All other cells = "not known", not barren. |
| **Evaluation** | 5-fold GroupKFold over 48 blocks of 50 km. ROC AUC 0.89. Top-10 % capture 67 % (95 % CI 54–82 %, block bootstrap). Baseline WofE 62 %; contact-only rule 38 %; random 10 %. Beats baseline in 97 % (capture) and 100 % (AUC) of paired block resamples. |
| **Selection caveat** | Three candidates tested in one run (two boosting variants, one ensemble); mild multiple-comparison risk. |
| **Explanations** | SHAP (TreeExplainer) on the boosting component; top-3 drivers stored for the top 5 % of cells. Dominant driver: distance to granite–greenstone contact. |
| **Uncertainty** | IQR of percentile across 30 block-bootstrap refits (WofE + boosting). Median 9.4 pts overall, 2.8 pts in the top 10 %. Measures label sensitivity only, not unexplored ground. |
| **Intended use** | Regional screening, a second opinion beside one's own data, teaching. |
| **Out of scope** | Investment decisions, tenement valuation, resource claims, drill targeting. 1 km cells and 1:500 000 geology cannot resolve individual pegmatites. |
| **Excluded inputs** | Geochemistry sample counts and "no sample" flags (encode search effort); geochemistry values in the published model (only measured where explorers went); terrane IDs (allow memorising regions). No employer or confidential data. |
| **Known weaknesses** | Search bias in labels; map-scale omissions; variable MINEDEX location precision; fold seams in out-of-fold maps. |
| **Land and people** | Ranked ground can include native title land, Aboriginal heritage places, conservation reserves and private land. Fieldwork requires permissions, heritage surveys and consent. |
| **Data licence** | GSWA and Geoscience Australia data, CC BY 4.0. |

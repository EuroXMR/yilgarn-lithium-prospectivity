# Where's the next pegmatite? · v1.0.0

An open lithium (LCT pegmatite) prospectivity model for the southern Yilgarn Craton, Western
Australia (119.0–122.6°E, 30.5–33.0°S), built only from open government data.

- Live map and write-up: https://polarvector.uk/research/lithium/
- Technical report: `technical_report.md` · Model card: `model_card.md`

> A prospectivity map ranks where to look. It is not a discovery, a resource estimate or
> investment advice. Ranked ground is not cleared for access.

## What's in here

| Path | What |
|---|---|
| `outputs/prospectivity_score.tif` | Percentile 0–100 per 1 km cell, EPSG:9473 (GDA2020 Australian Albers), NaN = no data |
| `outputs/prospectivity_uncertainty.tif` | Interquartile range of the percentile across 30 block-bootstrap refits |
| `outputs/top_cells.csv` | Top 1 % of cells: lon/lat, percentile, uncertainty, nearest known lithium site, SHAP drivers |
| `src/` | The full pipeline, one script per step |
| `run_all.sh` | Rebuilds everything from the official sources |

## Headline result
Under 5-fold cross-validation over 50 km blocks, the top 10 % of ground holds **67 %** of hidden
lithium cells (95 % CI 54–82 %), against 62 % for a 5-layer weights-of-evidence baseline and
10 % at random. ROC AUC 0.89.

## Reproduce
```bash
./run_all.sh
```
Python 3.11+. Downloads about 30 MB from GSWA (SLIP) and Geoscience Australia (NCI THREDDS).
Seeds are fixed; the published numbers come out of `reports/week5_results.json` and
`reports/week6_results.json`. Comments in the code are in Spanish.

The WAMEX report extraction (`download_wamex.py`, `fetch_abstracts.py`, `llm_extract.py`,
`verification_sheet.py`, `evaluate_llm.py`) is optional, needs an Anthropic API key and is
not used by the published model.

## Licence
Code MIT. Outputs CC BY 4.0, derived from GSWA and Geoscience Australia data (see `LICENSE`).

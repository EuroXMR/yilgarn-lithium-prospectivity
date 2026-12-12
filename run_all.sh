#!/usr/bin/env bash
# Rebuilds the whole model from the official open data sources.
# Needs Python 3.11+ and internet access to public-services.slip.wa.gov.au and thredds.nci.org.au.
set -euo pipefail
cd "$(dirname "$0")"
python -m venv .venv
.venv/bin/pip install -q -r requirements.txt
P=.venv/bin/python
$P src/download.py             # MINEDEX + 1:500k geology + structures (GSWA, SLIP)
$P src/labels.py               # lithium labels: filter, tier, merge within 2 km
$P src/eda.py                  # week 1 statistics
$P src/features.py             # 1 km grid + geology features
$P src/download_geophysics.py  # GA 2019 national grids (NCI THREDDS)
$P src/download_geochem.py     # GSWA geochemistry
$P src/features_wk3.py         # geophysics + geochemistry features
$P src/model_wk5.py            # baselines + spatial block cross-validation
$P src/model_wk6.py            # boosting, SHAP, uncertainty (about 1 minute)
$P src/release_wk8.py          # GeoTIFFs and top-cells CSV in outputs/
echo "Done. Compare reports/week5_results.json and reports/week6_results.json with the published numbers."

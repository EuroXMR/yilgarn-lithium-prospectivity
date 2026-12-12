"""Semana 8: salidas para SIG y paquete de código publicable.

- outputs/prospectivity_score.tif      percentil 0-100 (float32, EPSG:9473, 1 km, NaN = sin dato)
- outputs/prospectivity_uncertainty.tif IQR del percentil en 30 remuestreos por bloques (0-100)
- outputs/top_cells.csv                 1 % superior: centro lon/lat, percentil, incertidumbre, factores SHAP,
                                        yacimiento de litio conocido más cercano (km)
- Zip de publicación: código, requirements, licencia, cita, informe técnico, ficha del modelo y salidas.
  Sin datos brutos: run_all.sh los descarga de las fuentes oficiales.
"""
import shutil
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
WEB = ROOT / "web/downloads/public/research/lithium/downloads"  # Worker aparte: límite de 3 MB
VERSION = "1.0.0"
CELL = 1000
SRC_FILES = ["download.py", "labels.py", "eda.py", "features.py", "download_geophysics.py",
             "download_geochem.py", "features_wk3.py", "model_wk5.py", "model_wk6.py",
             "export_web_wk7.py", "release_wk8.py", "download_wamex.py", "fetch_abstracts.py",
             "verification_sheet.py", "llm_extract.py", "evaluate_llm.py"]


def write_tif(path, grid, x0, y0):
    """grid[iy, ix] con iy creciendo hacia el norte; GeoTIFF va de norte a sur."""
    ny, nx = grid.shape
    transform = from_origin(x0 - CELL / 2, y0 + (ny - .5) * CELL, CELL, CELL)
    with rasterio.open(path, "w", driver="GTiff", height=ny, width=nx, count=1, dtype="float32",
                       crs="EPSG:9473", transform=transform, nodata=np.nan, compress="deflate",
                       predictor=3) as dst:
        dst.write(grid[::-1].astype("float32"), 1)
        dst.update_tags(source="PolarVector Research, southern Yilgarn lithium prospectivity v" + VERSION,
                        licence="CC BY 4.0; derived from GSWA and Geoscience Australia data")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    d = pd.read_parquet(ROOT / "data/processed/prospectivity_wk6.parquet")
    nx, ny = d.ix.max() + 1, d.iy.max() + 1
    x0 = float((d.x - d.ix * CELL).median()); y0 = float((d.y - d.iy * CELL).median())
    for col, fn in [("score", "prospectivity_score.tif"), ("uncertainty", "prospectivity_uncertainty.tif")]:
        g = np.full((ny, nx), np.nan); g[d.iy, d.ix] = d[col] * 100
        write_tif(OUT / fn, g, x0, y0)

    top = d[d.score >= .99].copy()
    lon, lat = Transformer.from_crs(9473, 4326, always_xy=True).transform(top.x.values, top.y.values)
    top["lon"], top["lat"] = np.round(lon, 5), np.round(lat, 5)
    lab = gpd.read_file(ROOT / "data/processed/labels_li_study_area.geojson").to_crs(9473)
    lab = lab[lab.tier.isin(["A", "B"])]
    pts = gpd.GeoSeries(gpd.points_from_xy(top.x, top.y), crs=9473)
    dist = np.array([lab.distance(p).min() for p in pts]) / 1000
    near = [lab.iloc[int(np.argmin(lab.distance(p).values))]["name"] for p in pts]
    top = top.assign(percentile=(top.score * 100).round(2), uncertainty_iqr=(top.uncertainty * 100).round(2),
                     nearest_known_lithium=near, nearest_km=dist.round(1), drivers=top.top_drivers_gbm)
    cols = ["lon", "lat", "percentile", "uncertainty_iqr", "nearest_known_lithium", "nearest_km", "drivers"]
    top.sort_values("percentile", ascending=False)[cols].to_csv(OUT / "top_cells.csv", index=False)
    print(f"top 1 %: {len(top)} celdas; {int((top.nearest_km > 10).sum())} a más de 10 km de un sitio conocido")

    if not (ROOT / "release").exists():   # copia publicada: solo se regeneran las salidas
        print("salidas en", OUT); return
    name = f"yilgarn-lithium-prospectivity-v{VERSION}"
    WEB.mkdir(parents=True, exist_ok=True)
    zp = WEB / f"{name}.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in SRC_FILES:
            z.write(ROOT / "src" / f, f"{name}/src/{f}")
        for f in ["release/README.md", "release/LICENSE", "release/CITATION.cff", "release/requirements.txt",
                  "release/run_all.sh", "reports/technical_report.md", "reports/model_card.md"]:
            z.write(ROOT / f, f"{name}/{Path(f).name}")
        for f in OUT.iterdir():
            z.write(f, f"{name}/outputs/{f.name}")
    for f in OUT.iterdir():
        shutil.copy(f, WEB / f.name)
    print("zip:", zp.name, round(zp.stat().st_size / 1e3), "KB")


if __name__ == "__main__":
    main()

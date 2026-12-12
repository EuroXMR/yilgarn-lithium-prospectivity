"""Semana 3: añade geofísica (Geoscience Australia, 2019) y geoquímica (GSWA) a la malla.

Geofísica, muestreada en el centro de cada celda de 1 km:
  magnetismo reducido al polo (RTP) y su 1.ª derivada vertical, rugosidad magnética en 5 km,
  gravimetría de Bouguer (CSCBA) y su 1.ª derivada vertical,
  radiometría K, Th, U y razones Th/K, U/Th, U/K.
Geoquímica (muestras de roca, sondeo y regolito de GSWA), en un radio de 5 km:
  máximo log10 de Li, Cs, Rb, Ta y Sn; mínimo K/Rb (valores bajos = fraccionamiento,
  típico de granitos fértiles y pegmatitas); número de muestras (indicador de sesgo de
  muestreo, que NO se usará como variable predictiva).
Salidas: data/processed/grid_features_wk3.parquet, reports/week3_features.md
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
GEO = ROOT / "data/raw/geophysics"
RADIUS = 5000  # m


def sample_grid(nc: Path, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    da = xr.open_dataset(nc)["Band1"]
    v = da.sel(lon=xr.DataArray(lon), lat=xr.DataArray(lat), method="nearest").values.astype(float)
    v[(v < -1e30) | (v > 1e30)] = np.nan
    return v


def main() -> None:
    g = pd.read_parquet(ROOT / "data/processed/grid_features.parquet")
    lon, lat = Transformer.from_crs("EPSG:9473", "EPSG:4326", always_xy=True).transform(g["x"].values, g["y"].values)

    for name in ("mag_tmi_rtp", "mag_tmi_rtp_1vd", "grav_cscba", "grav_cscba_1vd", "rad_k", "rad_th", "rad_u"):
        g[name] = sample_grid(GEO / f"{name}.nc", lon, lat)
    eps = 1e-3
    g["rad_th_k"] = g["rad_th"] / (g["rad_k"] + eps)
    g["rad_u_th"] = g["rad_u"] / (g["rad_th"] + eps)
    g["rad_u_k"] = g["rad_u"] / (g["rad_k"] + eps)

    # Rugosidad magnética: desviación típica local de la 1VD en ~5 km (11 x 11 celdas).
    H, W = g["iy"].max() + 1, g["ix"].max() + 1
    a = np.zeros((H, W)); m = np.zeros((H, W))
    v = g["mag_tmi_rtp_1vd"].fillna(0).values
    a[g["iy"], g["ix"]] = v; m[g["iy"], g["ix"]] = 1
    mean = uniform_filter(a, 11) / np.maximum(uniform_filter(m, 11), 1e-9)
    mean2 = uniform_filter(a ** 2, 11) / np.maximum(uniform_filter(m, 11), 1e-9)
    g["mag_1vd_roughness_5km"] = np.sqrt(np.maximum(mean2 - mean ** 2, 0))[g["iy"], g["ix"]]

    # Geoquímica en un radio de 5 km.
    s = gpd.read_file(ROOT / "data/raw/gswa_geochem.geojson").to_crs("EPSG:9473")
    for c in ("li_ppm", "cs_ppm", "rb_ppm", "ta_ppm", "sn_ppm", "k_ppm", "k2o_pct"):
        s[c] = pd.to_numeric(s[c], errors="coerce")
        s.loc[s[c] <= 0, c] = np.nan
    s["k_ppm"] = s["k_ppm"].fillna(s["k2o_pct"] * 8301)  # K2O % -> K ppm
    s["k_rb"] = s["k_ppm"] / s["rb_ppm"]
    tree = cKDTree(np.c_[s.geometry.x, s.geometry.y])
    neigh = tree.query_ball_point(np.c_[g["x"], g["y"]], r=RADIUS)
    g["geochem_n_5km"] = [len(n) for n in neigh]
    for c, agg in (("li_ppm", "max"), ("cs_ppm", "max"), ("rb_ppm", "max"), ("ta_ppm", "max"), ("sn_ppm", "max"),
                   ("k_rb", "min")):
        vals = s[c].values
        out = np.full(len(g), np.nan)
        for i, n in enumerate(neigh):
            if n:
                x = vals[n]
                x = x[~np.isnan(x)]
                if len(x):
                    out[i] = x.max() if agg == "max" else x.min()
        name = f"geochem_{agg}_{c.replace('_ppm', '')}_5km"
        g[name] = np.log10(out) if agg == "max" else out

    g.to_parquet(ROOT / "data/processed/grid_features_wk3.parquet", index=False)

    rows = []
    new = ["mag_tmi_rtp", "mag_tmi_rtp_1vd", "mag_1vd_roughness_5km", "grav_cscba", "grav_cscba_1vd",
           "rad_k", "rad_th", "rad_u", "rad_th_k", "rad_u_th", "rad_u_k",
           "geochem_max_li_5km", "geochem_max_cs_5km", "geochem_max_rb_5km", "geochem_max_ta_5km",
           "geochem_max_sn_5km", "geochem_min_k_rb_5km", "geochem_n_5km"]
    for f in new:
        ok = g[f].notna()
        if g.loc[ok, "label"].nunique() < 2:
            continue
        auc = roc_auc_score(g.loc[ok, "label"], g.loc[ok, f])
        rows.append({"feature": f, "cells_with_data_%": round(100 * ok.mean(), 1),
                     "positives_with_data": int(g.loc[ok, "label"].sum()),
                     "AUC_high_is_prospective": round(auc, 3),
                     "signal_strength": round(abs(auc - 0.5) * 2, 3)})
    rank = pd.DataFrame(rows).sort_values("signal_strength", ascending=False)
    md = [
        "# Week 3: geophysics and geochemistry",
        "",
        "- Geophysics: Geoscience Australia 2019 national compilations (magnetics RTP and 1VD, "
        "Bouguer gravity and 1VD, filtered radiometrics K/Th/U), sampled at each 1 km cell centre.",
        f"- Geochemistry: {len(s):,} GSWA rock/drill/regolith samples in the study area; summarised within 5 km of each cell.",
        "",
        "## Each new feature on its own",
        "",
        "AUC < 0.5 means *lower* values go with lithium (for example, low K/Rb). "
        "`signal_strength` = |AUC − 0.5| × 2, so 0 = no signal and 1 = perfect, whichever the direction.",
        "",
        rank.to_markdown(index=False),
        "",
        "## Caveats",
        "",
        "- `geochem_n_5km` measures **where people sampled**, not geology. It is a bias indicator and will not be a model input.",
        "- Geochemistry covers only part of the area; its AUCs are computed on cells with data.",
        "- Grids are point-sampled (not averaged) at ~500 m before being assigned to 1 km cells.",
    ]
    (ROOT / "reports/week3_features.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()

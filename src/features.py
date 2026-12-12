"""Semana 2: malla común de 1 km y variables geológicas por celda.

Cada celda (1 km x 1 km, GDA2020 / Australian Albers) recibe variables derivadas del mapa
geológico 1:500 000 de GSWA, siguiendo el modelo de sistema mineral de las pegmatitas LCT:
  - fuente: granitos (distancia, proporción de granito en 5 km);
  - camino: fallas y zonas de cizalla (distancia, densidad en 5 km);
  - trampa: rocas verdes y contactos granito–rocas verdes; roca encajante.
Además asigna la etiqueta (celda con un sitio A o B) y un bloque espacial de 50 km para la
validación cruzada de las semanas 5 y 6.

Salidas: data/processed/grid_features.parquet y reports/week2_features.md
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter
from shapely.geometry import box
from sklearn.metrics import roc_auc_score

from eda import rock_class

ROOT = Path(__file__).resolve().parent.parent
CRS = "EPSG:9473"
CELL = 1000  # m
BLOCK = 50_000  # m, bloques para validación espacial


def host_detail(desc: str) -> str:
    """Roca dominante según la descripción: gana el término que aparece primero,
    ignorando lo que va tras 'minor', 'subordinate' o 'may include' (no es dominante)."""
    import re
    d = str(desc).lower()
    d = re.split(r"\b(minor|subordinate|may include|locally with|includes local)\b", d)[0]
    keys = {"ultramafic": ("ultramafic", "komatiite", "peridotite"),
            "mafic": ("mafic", "basalt", "dolerite", "gabbro", "amphibolite"),
            "sedimentary": ("sediment", "siltstone", "shale", "sandstone", "chert", "banded iron"),
            "felsic_volcanic": ("felsic", "rhyolite", "dacite", "andesite")}
    best, pos = "other", len(d) + 1
    for cls, words in keys.items():
        for w in words:
            i = d.find(w)
            # 'mafic' aparece dentro de 'ultramafic': solo cuenta como palabra propia.
            if w == "mafic":
                m = re.search(r"(?<!ultra)mafic", d)
                i = m.start() if m else -1
            if 0 <= i < pos:
                best, pos = cls, i
    return best


def main() -> None:
    study = gpd.GeoSeries([box(119.0, -33.0, 122.6, -30.5)], crs=4326).to_crs(CRS).iloc[0]
    geo = gpd.clip(gpd.read_file(ROOT / "data/raw/gswa_500k_bedrock_geology.geojson").to_crs(CRS), study)
    geo["rock"] = geo.apply(rock_class, axis=1)
    geo["detail"] = geo["descriptn"].map(host_detail)
    faults = gpd.read_file(ROOT / "data/raw/gswa_500k_linear_structures.geojson").to_crs(CRS)
    faults = gpd.clip(faults[faults["feature"].str.contains("Fault", na=False)], study)
    major = faults[faults["feature"].str.contains("major", na=False)]
    lab = gpd.read_file(ROOT / "data/processed/labels_li_study_area.geojson").to_crs(CRS)

    # Malla de celdas cuyo centro cae sobre basamento cartografiado.
    minx, miny, maxx, maxy = study.bounds
    xs = np.arange(minx + CELL / 2, maxx, CELL)
    ys = np.arange(miny + CELL / 2, maxy, CELL)
    gx, gy = np.meshgrid(xs, ys)
    pts = gpd.GeoDataFrame({"ix": np.tile(np.arange(len(xs)), len(ys)), "iy": np.repeat(np.arange(len(ys)), len(xs))},
                           geometry=gpd.points_from_xy(gx.ravel(), gy.ravel()), crs=CRS)
    j = gpd.sjoin(pts, geo[["rock", "detail", "code", "geometry"]], how="inner", predicate="within")
    g = j[~j.index.duplicated()].drop(columns="index_right").copy()
    print("celdas:", len(g))

    granite = geo[geo["rock"] == "granitoid"].union_all()
    green = geo[geo["rock"] == "greenstone"].union_all()
    contact = granite.boundary.intersection(green.buffer(50))
    gs = g.geometry
    g["dist_contact_km"] = gs.distance(contact) / 1000
    g["dist_granite_km"] = gs.distance(granite) / 1000
    g["dist_greenstone_km"] = gs.distance(green) / 1000
    g["dist_fault_km"] = gs.distance(faults.union_all()) / 1000
    g["dist_major_fault_km"] = gs.distance(major.union_all()) / 1000 if len(major) else np.nan

    # Variables de vecindario (ventana de 11 x 11 celdas, unos 5 km de radio).
    H, W = len(ys), len(xs)

    def neigh(values: pd.Series) -> np.ndarray:
        a = np.zeros((H, W))
        a[g["iy"], g["ix"]] = values.values
        return uniform_filter(a, size=11, mode="constant")[g["iy"], g["ix"]]

    g["greenstone_frac_5km"] = neigh((g["rock"] == "greenstone").astype(float))
    g["granite_frac_5km"] = neigh((g["rock"] == "granitoid").astype(float))
    # Densidad de fallas: km de falla por celda, luego media en la ventana.
    cells = gpd.GeoDataFrame(g[["ix", "iy"]], geometry=g.geometry.buffer(CELL / 2, cap_style=3), crs=CRS)
    seg = gpd.overlay(faults[["geometry"]], cells, how="intersection", keep_geom_type=True)
    flen = seg.assign(L=seg.length / 1000).groupby(["iy", "ix"])["L"].sum()
    g["fault_km_in_cell"] = [flen.get((iy, ix), 0.0) for iy, ix in zip(g["iy"], g["ix"])]
    g["fault_density_5km"] = neigh(g["fault_km_in_cell"])

    for r in ("greenstone", "granitoid"):
        g[f"in_{r}"] = (g["rock"] == r).astype(int)
    for d in ("ultramafic", "mafic", "sedimentary", "felsic_volcanic"):
        g[f"host_{d}"] = ((g["rock"] == "greenstone") & (g["detail"] == d)).astype(int)

    # Etiquetas: celda positiva si contiene un sitio A o B.
    pos = lab[lab["tier"].isin(["A", "B"])]
    pix = ((pos.geometry.x - minx) // CELL).astype(int)
    piy = ((pos.geometry.y - miny) // CELL).astype(int)
    pos_cells = set(zip(piy, pix))
    g["label"] = [int((iy, ix) in pos_cells) for iy, ix in zip(g["iy"], g["ix"])]
    tc = lab[lab["tier"] == "C"]
    tcs = set(zip(((tc.geometry.y - miny) // CELL).astype(int), ((tc.geometry.x - minx) // CELL).astype(int)))
    g["target_C"] = [int((iy, ix) in tcs) for iy, ix in zip(g["iy"], g["ix"])]
    g["block"] = ((g.geometry.x - minx) // BLOCK).astype(int).astype(str) + "_" + ((g.geometry.y - miny) // BLOCK).astype(int).astype(str)

    feats = ["dist_contact_km", "dist_granite_km", "dist_greenstone_km", "dist_fault_km", "dist_major_fault_km",
             "greenstone_frac_5km", "granite_frac_5km", "fault_density_5km", "in_greenstone", "in_granitoid",
             "host_ultramafic", "host_mafic", "host_sedimentary", "host_felsic_volcanic"]
    out = g.copy()
    out["x"], out["y"] = out.geometry.x, out.geometry.y
    out = pd.DataFrame(out.drop(columns="geometry"))
    out.to_parquet(ROOT / "data/processed/grid_features.parquet", index=False)

    # Ranking univariante: AUC de cada variable sola (distancias: menor = más prospectivo).
    rows = []
    for f in feats:
        v = out[f].fillna(out[f].max())
        auc = roc_auc_score(out["label"], -v if f.startswith("dist_") else v)
        rows.append({"feature": f, "single_feature_AUC": round(auc, 3),
                     "median_on_lithium_cells": round(out.loc[out.label == 1, f].median(), 2),
                     "median_all_cells": round(out[f].median(), 2)})
    rank = pd.DataFrame(rows).sort_values("single_feature_AUC", ascending=False)
    md = [
        "# Week 2: common grid and geological features",
        "",
        f"- Grid: {CELL // 1000} km cells, GDA2020 / Australian Albers; **{len(out):,} cells** on mapped bedrock.",
        f"- Positive cells (contain an A or B lithium site): **{out.label.sum()}** "
        f"({100 * out.label.mean():.2f}% of cells). Target-only cells (C, not positives): {out.target_C.sum()}.",
        f"- Spatial blocks for validation: {out.block.nunique()} blocks of {BLOCK // 1000} km.",
        "",
        "## Each feature on its own",
        "",
        "AUC = 0.5 is no better than chance; 1.0 is perfect. For distances, closer is treated as more prospective. "
        "This is a sanity check, not a model, and features are correlated with each other.",
        "",
        rank.to_markdown(index=False),
        "",
        "## Caveats",
        "",
        "- Only 1:500k geology so far: geophysics and geochemistry arrive in week 3.",
        "- Single-feature AUCs are inflated by search bias (explorers also look near contacts).",
        "- Terrane identity is deliberately **not** a feature: it would let the model memorise regions instead of geology.",
    ]
    (ROOT / "reports/week2_features.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()

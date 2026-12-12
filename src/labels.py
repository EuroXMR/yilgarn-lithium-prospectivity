"""Semana 1: etiquetas de litio limpias a partir de MINEDEX.

Reglas (decididas antes de modelar, para no hacer trampas después):
1. Solo sitios cuya lista de commodities incluye Li o Li2O (se excluye, p. ej., "Lignite").
2. Se excluyen 'Infrastructure' y 'Other' (plantas, pilas, accesos: no son mineralización).
3. Niveles de confianza de la etiqueta:
   A = Mine / Deposit (mineralización económica demostrada)
   B = Prospect / Occurrence (mineralización observada)
   C = Target / Geological Observation (idea de exploración: NO es un positivo)
4. Se agrupan los sitios a menos de 2 km en un solo punto (varios tajos de la misma mina
   contarían varias veces y engañarían a la validación).
"""
import re
from pathlib import Path

import geopandas as gpd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CRS = "EPSG:9473"  # GDA2020 / Australian Albers (metros)
BBOX = (119.0, -33.0, 122.6, -30.5)
TIER = {"Mine": "A", "Deposit": "A", "Prospect": "B", "Occurrence": "B",
        "Target": "C", "Geological Observation": "C"}


def has_lithium(commodities: str) -> bool:
    toks = [t.strip() for t in re.split(r"[,;/]", commodities or "")]
    return any(t in ("Li", "Li2O") or t.startswith("Li2O") for t in toks)


def cluster(gdf: gpd.GeoDataFrame, dist_m: float = 2000) -> gpd.GeoDataFrame:
    """Agrupa puntos a menos de dist_m (enlace simple) y conserva el mejor nivel."""
    pts = np.c_[gdf.geometry.x, gdf.geometry.y]
    lab = -np.ones(len(pts), int)
    k = 0
    for i in range(len(pts)):
        if lab[i] >= 0:
            continue
        stack, lab[i] = [i], k
        while stack:
            j = stack.pop()
            near = np.where((np.hypot(*(pts - pts[j]).T) < dist_m) & (lab < 0))[0]
            lab[near] = k
            stack += near.tolist()
        k += 1
    gdf = gdf.assign(cluster=lab)
    rows = []
    for c, g in gdf.groupby("cluster"):
        best = g.sort_values("tier").iloc[0]
        rows.append({"cluster": c, "tier": best["tier"], "name": best["short_name"],
                     "site_type": best["site_type_"], "stage": best["site_stage"],
                     "n_sites": len(g), "site_codes": ",".join(g["site_code"]),
                     "geometry": g.geometry.union_all().centroid})
    return gpd.GeoDataFrame(rows, crs=gdf.crs)


def main() -> None:
    m = gpd.read_file(ROOT / "data/raw/minedex_li_ta.geojson")
    m = m[m["site_commo"].map(has_lithium)]
    m = m[~m["site_type_"].isin(["Infrastructure", "Other"])].copy()
    m["tier"] = m["site_type_"].map(TIER).fillna("C")
    state = m.to_crs(CRS)
    box = m.cx[BBOX[0]:BBOX[2], BBOX[1]:BBOX[3]].to_crs(CRS)

    out = ROOT / "data/processed"
    out.mkdir(parents=True, exist_ok=True)
    labels = cluster(box)
    labels.to_crs(4326).to_file(out / "labels_li_study_area.geojson", driver="GeoJSON")
    cluster(state).to_crs(4326).to_file(out / "labels_li_state.geojson", driver="GeoJSON")

    print(f"Sitios de litio en todo WA (sin infraestructura): {len(state)}")
    print(f"Sitios en el área de estudio: {len(box)} -> {len(labels)} puntos tras agrupar a 2 km")
    print(labels["tier"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()

"""Semana 1: primera mirada a los datos. ¿Dónde aparece el litio respecto a la geología?

Compara los puntos de litio (niveles A+B) con 5.000 puntos aleatorios de fondo dentro del
área de estudio. Todavía no es un modelo: son las primeras pistas para escoger las
variables de la semana 2. Salidas: reports/week1_eda.md y reports/week1_map.png
"""
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CRS = "EPSG:9473"
RNG = np.random.default_rng(42)


def rock_class(row) -> str:
    name, desc = str(row["unitname"]).lower(), str(row["descriptn"]).lower()
    if "greenstone" in name:
        return "greenstone"
    if "granit" in name or any(k in desc for k in ("granit", "monzogranite", "granodiorite", "syenite")):
        return "granitoid"
    if "dyke" in name or "dolerite" in desc:
        return "dyke"
    return "other"


def main() -> None:
    from shapely.geometry import box as bbox_poly
    study = gpd.GeoSeries([bbox_poly(119.0, -33.0, 122.6, -30.5)], crs=4326).to_crs(CRS).iloc[0]
    geo = gpd.read_file(ROOT / "data/raw/gswa_500k_bedrock_geology.geojson").to_crs(CRS)
    geo = gpd.clip(geo, study)
    geo["rock"] = geo.apply(rock_class, axis=1)
    faults = gpd.read_file(ROOT / "data/raw/gswa_500k_linear_structures.geojson").to_crs(CRS)
    faults = gpd.clip(faults[faults["feature"].str.contains("Fault", na=False)], study)
    lab = gpd.read_file(ROOT / "data/processed/labels_li_study_area.geojson").to_crs(CRS)
    pos = lab[lab["tier"].isin(["A", "B"])].copy()

    # Fondo: puntos aleatorios dentro de los polígonos geológicos.
    area = geo.union_all()
    minx, miny, maxx, maxy = area.bounds
    cand = gpd.GeoSeries(gpd.points_from_xy(RNG.uniform(minx, maxx, 20000),
                                            RNG.uniform(miny, maxy, 20000)), crs=CRS)
    bg = gpd.GeoDataFrame(geometry=cand[cand.within(area)].iloc[:5000].values, crs=CRS)

    granite = geo[geo["rock"] == "granitoid"].union_all()
    green = geo[geo["rock"] == "greenstone"].union_all()
    contact = granite.boundary.intersection(green.buffer(50))
    fault_u = faults.union_all()

    def feats(g: gpd.GeoDataFrame) -> pd.DataFrame:
        j = gpd.sjoin(g[["geometry"]], geo[["rock", "geometry"]], how="left", predicate="within")
        j = j[~j.index.duplicated()]
        return pd.DataFrame({
            "host_rock": j["rock"].fillna("outside").values,
            "dist_contact_km": g.geometry.distance(contact).values / 1000,
            "dist_fault_km": g.geometry.distance(fault_u).values / 1000,
        })

    fp, fb = feats(pos), feats(bg)
    host = pd.DataFrame({"lithium_sites_%": fp["host_rock"].value_counts(normalize=True) * 100,
                         "background_%": fb["host_rock"].value_counts(normalize=True) * 100}).fillna(0).round(1)
    host["enrichment"] = (host["lithium_sites_%"] / host["background_%"].replace(0, np.nan)).round(2)

    def share_within(s, km):
        return round(100 * (s <= km).mean(), 1)

    dist = pd.DataFrame({
        "metric": ["median km to granite-greenstone contact", "% within 2 km of contact",
                   "median km to mapped fault/shear", "% within 2 km of fault/shear"],
        "lithium_sites": [round(fp["dist_contact_km"].median(), 1), share_within(fp["dist_contact_km"], 2),
                          round(fp["dist_fault_km"].median(), 1), share_within(fp["dist_fault_km"], 2)],
        "background": [round(fb["dist_contact_km"].median(), 1), share_within(fb["dist_contact_km"], 2),
                       round(fb["dist_fault_km"].median(), 1), share_within(fb["dist_fault_km"], 2)],
    })

    rep = ROOT / "reports"
    rep.mkdir(exist_ok=True)
    md = [
        "# Week 1: first look at the data",
        "",
        f"- Study area: southern Yilgarn Craton (119.0–122.6°E, 30.5–33.0°S), about {area.area / 1e6:,.0f} km² of mapped bedrock.",
        f"- Lithium labels after cleaning and 2 km clustering: **{len(lab)}** "
        f"(A = mine/deposit: {sum(lab.tier == 'A')}, B = prospect/occurrence: {sum(lab.tier == 'B')}, "
        f"C = target, not used as positive: {sum(lab.tier == 'C')}).",
        "- Compared against 5,000 random background points in the same area.",
        "",
        "## Host rock (1:500k interpreted bedrock geology)",
        "",
        host.to_markdown(),
        "",
        "Enrichment > 1 means lithium sites sit in that rock type more often than chance.",
        "",
        "## Distance to structures",
        "",
        dist.to_markdown(index=False),
        "",
        "## Caveats",
        "",
        "- These are descriptive statistics, not a model. Known sites reflect where people explored, not only where lithium is (search bias).",
        "- At 1:500 000, small pegmatite-hosting units and many faults are not mapped.",
        "- Next (week 2): a common grid, proper features, and spatial block validation.",
    ]
    (rep / "week1_eda.md").write_text("\n".join(md))
    print("\n".join(md))

    fig, ax = plt.subplots(figsize=(9, 7), dpi=150)
    colors = {"granitoid": "#f2b8b5", "greenstone": "#9fd3a5", "dyke": "#bbbbbb", "other": "#e8e2d0"}
    for r, c in colors.items():
        geo[geo["rock"] == r].plot(ax=ax, color=c, linewidth=0, label=r)
    faults.plot(ax=ax, color="#555", linewidth=0.4)
    lab[lab.tier == "C"].plot(ax=ax, color="#999", markersize=10, marker="x", label="target (C)")
    lab[lab.tier == "B"].plot(ax=ax, color="#1f4e9c", markersize=16, label="prospect/occurrence (B)")
    lab[lab.tier == "A"].plot(ax=ax, color="#c2410c", markersize=40, marker="*", label="mine/deposit (A)")
    ax.set_title("Lithium sites vs bedrock geology, southern Yilgarn (week 1)")
    ax.set_axis_off()
    ax.legend(loc="lower left", fontsize=7, frameon=True)
    fig.text(0.01, 0.01, "Data: GSWA MINEDEX, 1:500k interpreted bedrock geology & linear structures (CC BY 4.0)",
             fontsize=6, color="#555")
    fig.tight_layout()
    fig.savefig(rep / "week1_map.png")


if __name__ == "__main__":
    main()

"""Semana 7: exporta el mapa de prospectividad para la web interactiva.

- score.png / uncertainty.png: rásters en Web Mercator (encajan exactos en Leaflet como ImageOverlay).
- cells.json: rejilla compacta (percentil e incertidumbre en 0-255, base64), origen en Albers
  (EPSG:9473) para que el navegador localice la celda pinchada, y los 3 factores SHAP del 5 % superior.
"""
import base64
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Transformer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web/public/research/lithium"
CELL = 1000
WIDTH = 1600


def main() -> None:
    d = pd.read_parquet(ROOT / "data/processed/prospectivity_wk6.parquet")
    nx, ny = d.ix.max() + 1, d.iy.max() + 1
    x0 = float((d.x - d.ix * CELL).median())   # centro de la celda (0, 0)
    y0 = float((d.y - d.iy * CELL).median())
    S = np.full((ny, nx), np.nan); U = np.full((ny, nx), np.nan)
    S[d.iy, d.ix] = d.score; U[d.iy, d.ix] = d.uncertainty

    # extensión en Mercator
    to_ll = Transformer.from_crs(9473, 4326, always_xy=True)
    to_merc = Transformer.from_crs(4326, 3857, always_xy=True)
    merc_to_alb = Transformer.from_crs(3857, 9473, always_xy=True)
    cx = x0 + np.array([-.5, nx - .5]) * CELL; cy = y0 + np.array([-.5, ny - .5]) * CELL
    bx, by = np.meshgrid(np.linspace(*cx, 50), np.linspace(*cy, 50))
    lon, lat = to_ll.transform(bx.ravel(), by.ravel())
    mx, my = to_merc.transform(lon, lat)
    mx0, mx1, my0, my1 = min(mx), max(mx), min(my), max(my)
    H = int(WIDTH * (my1 - my0) / (mx1 - mx0))
    px, py = np.meshgrid(np.linspace(mx0, mx1, WIDTH), np.linspace(my1, my0, H))
    ax, ay = merc_to_alb.transform(px.ravel(), py.ravel())
    ix = np.rint((ax - x0) / CELL).astype(int); iy = np.rint((ay - y0) / CELL).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)

    def render(G, cmap, fn, alpha=235):
        v = np.full(ix.shape, np.nan); v[ok] = G[iy[ok], ix[ok]]
        rgba = (matplotlib.colormaps[cmap](np.nan_to_num(v)) * 255).astype(np.uint8)
        rgba[:, 3] = np.where(np.isnan(v), 0, alpha)
        im = Image.fromarray(rgba.reshape(H, WIDTH, 4), "RGBA")
        im.quantize(colors=96, method=Image.Quantize.FASTOCTREE).save(OUT / fn, optimize=True)

    render(S, "inferno", "score.png")
    render(np.clip(U / 0.3, 0, 1), "viridis", "uncertainty.png")
    lon0, lat0 = Transformer.from_crs(3857, 4326, always_xy=True).transform([mx0, mx1], [my0, my1])

    def b64(G):
        a = np.where(np.isnan(G), 255, np.clip(np.rint(G * 254), 0, 254)).astype(np.uint8)
        return base64.b64encode(a.tobytes()).decode()

    # "Nombre (+0.42); ..." -> índices a una lista de nombres + contribución x100
    names, drivers = [], {}
    for r in d.itertuples():
        if not r.top_drivers_gbm:
            continue
        row = []
        for part in r.top_drivers_gbm.split("; "):
            name, val = part.rsplit(" (+", 1)
            if name not in names:
                names.append(name)
            row.append([names.index(name), round(float(val.rstrip(")")) * 100)])
        drivers[f"{r.ix}_{r.iy}"] = row
    meta = {"nx": int(nx), "ny": int(ny), "x0": x0, "y0": y0, "cell": CELL,
            "proj": "+proj=aea +lat_0=0 +lon_0=132 +lat_1=-18 +lat_2=-36 +x_0=0 +y_0=0 +ellps=GRS80 +units=m +no_defs",
            "bounds": [[lat0[0], lon0[0]], [lat0[1], lon0[1]]],
            "score": b64(S), "unc": b64(np.clip(U, 0, 1)), "driver_names": names, "drivers": drivers,
            "model": "week-6 ensemble (weights of evidence + gradient boosting)"}
    (OUT / "cells.json").write_text(json.dumps(meta, separators=(",", ":")))
    print("raster", WIDTH, "x", H, "| cells", nx, "x", ny, "| drivers", len(drivers),
          "| cells.json", round((OUT / "cells.json").stat().st_size / 1e3), "KB")


if __name__ == "__main__":
    main()

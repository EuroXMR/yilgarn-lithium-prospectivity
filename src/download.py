"""Semana 1: descarga reproducible de los datos abiertos de GSWA (CC BY 4.0).

Fuentes (servicios ArcGIS REST públicos de SLIP, Gobierno de Australia Occidental):
- MINEDEX (DMIRS-001): minas, yacimientos, prospectos y ocurrencias.
- 1:500 000 State interpreted bedrock geology (DMIRS-016).
- 1:500 000 State linear structures (DMIRS-015).
- Tectonic units 1:500 000 (DMIRS-037).

Uso: python src/download.py
"""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
SLIP = "https://public-services.slip.wa.gov.au/public/rest/services/SLIP_Public_Services"
# Área de estudio: sur del cratón de Yilgarn (Southern Cross, Forrestania, Mt Holland,
# Mt Marion, Bald Hill, Londonderry). lon_min, lat_min, lon_max, lat_max en WGS84.
BBOX = (119.0, -33.0, 122.6, -30.5)


def query(url: str, params: dict) -> list:
    """Descarga todas las entidades de una capa, paginando, en GeoJSON (EPSG:4326)."""
    feats, offset = [], 0
    while True:
        q = dict(params, f="geojson", outSR=4326, outFields="*",
                 resultOffset=offset, resultRecordCount=1000)
        data = json.load(urllib.request.urlopen(f"{url}/query?{urllib.parse.urlencode(q)}", timeout=180))
        page = data.get("features", [])
        feats += page
        if not data.get("exceededTransferLimit") and len(page) < 1000:
            return feats
        offset += len(page)
        time.sleep(0.5)


def save(name: str, feats: list) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / f"{name}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    print(f"{name}: {len(feats)} entidades")


def main() -> None:
    # MINEDEX: todo el estado, filtrado por estaño-tántalo-litio (el filtro fino va en labels.py).
    save("minedex_li_ta", query(
        f"{SLIP}/Industry_and_Mining/MapServer/0",
        {"where": "UPPER(target_com) LIKE '%LITHIUM%' OR site_commo LIKE '%Li%' OR UPPER(target_com) LIKE '%TANTAL%'"},
    ))
    box = {"where": "1=1", "geometry": ",".join(map(str, BBOX)), "geometryType": "esriGeometryEnvelope",
           "inSR": 4326, "spatialRel": "esriSpatialRelIntersects"}
    geo = f"{SLIP}/Geology_and_Soils_Map/MapServer"
    save("gswa_500k_bedrock_geology", query(f"{geo}/4", box))
    save("gswa_500k_linear_structures", query(f"{geo}/1", box))
    save("gswa_500k_tectonic_units", query(f"{geo}/14", box))


if __name__ == "__main__":
    main()

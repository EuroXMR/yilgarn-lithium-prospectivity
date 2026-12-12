"""Semana 4: metadatos y resúmenes de informes WAMEX (DMIRS-033, CC BY 4.0) del área de estudio.
Cada informe trae: número A, título, año, empresa, tipo, resumen (abstract), palabras clave,
commodity objetivo y el polígono del área que cubre."""
import json, time, urllib.parse, urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data/raw/wamex_reports.geojson"
URL = ("https://public-services.slip.wa.gov.au/public/rest/services/SLIP_Public_Services/"
       "Industry_and_Mining/MapServer/22/query")
FIELDS = "anumber,title,report_year,author_company,report_type,abstract,keywords,target_commodity,operator,project"


def main() -> None:
    feats, off = [], 0
    while True:
        q = dict(where="1=1", geometry="119,-33,122.6,-30.5", geometryType="esriGeometryEnvelope", inSR=4326,
                 spatialRel="esriSpatialRelIntersects", outFields=FIELDS, f="geojson", outSR=4326,
                 resultOffset=off, resultRecordCount=1000, maxAllowableOffset=0.01)
        d = json.load(urllib.request.urlopen(URL + "?" + urllib.parse.urlencode(q), timeout=300))
        page = d.get("features", [])
        feats += page
        print(off + len(page), flush=True)
        if not d.get("exceededTransferLimit") and len(page) < 1000:
            break
        off += len(page)
        time.sleep(0.5)
    OUT.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    print("informes:", len(feats))


if __name__ == "__main__":
    main()

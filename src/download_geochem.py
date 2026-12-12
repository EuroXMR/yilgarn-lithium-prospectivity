"""Semana 3: geoquímica de GSWA (DMIRS-047, CC BY 4.0) dentro del área de estudio.
Elementos útiles para pegmatitas LCT: Li, Cs, Rb, Ta, Nb, Sn (más K para la razón K/Rb)."""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data/raw/gswa_geochem.geojson"
URL = ("https://public-services.slip.wa.gov.au/public/rest/services/SLIP_Public_Services/"
       "Geology_and_Soils_Map/MapServer/20/query")
FIELDS = "sampleid,dataset,sampletype,lithname,reliability,li_ppm,cs_ppm,rb_ppm,ta_ppm,nb_ppm,sn_ppm,k_ppm,k2o_pct"


def main() -> None:
    feats, off = [], 0
    while True:
        q = dict(where="1=1", geometry="119,-33,122.6,-30.5", geometryType="esriGeometryEnvelope", inSR=4326,
                 spatialRel="esriSpatialRelIntersects", outFields=FIELDS, f="geojson", outSR=4326,
                 resultOffset=off, resultRecordCount=1000)
        d = json.load(urllib.request.urlopen(URL + "?" + urllib.parse.urlencode(q), timeout=180))
        page = d.get("features", [])
        feats += page
        if not d.get("exceededTransferLimit") and len(page) < 1000:
            break
        off += len(page)
        time.sleep(0.5)
    OUT.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    print("muestras:", len(feats))


if __name__ == "__main__":
    main()

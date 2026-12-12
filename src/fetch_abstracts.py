"""Semana 4: descarga el resumen COMPLETO de una muestra de informes WAMEX.
Muestra = todos los informes con palabras clave de pegmatita/litio/tántalo + 200 al azar
sin ellas (para medir lo que la búsqueda por palabras clave no ve). 1 petición/segundo."""
import html, json, re, time, urllib.request
from pathlib import Path
import geopandas as gpd

ROOT = Path(__file__).resolve().parent.parent
KW = re.compile(r"pegmatit|spodumene|lepidolite|petalite|lithium|li2o|tantal|caesium|cesium|pollucite|columbite|beryl")


def main() -> None:
    w = gpd.read_file(ROOT / "data/raw/wamex_reports.geojson")
    text = (w["title"].fillna("") + " " + w["abstract"].fillna("") + " " + w["keywords"].fillna("")).str.lower()
    w["keyword_hit"] = text.str.contains(KW)
    sample = pd_concat = None
    hits = w[w["keyword_hit"]]
    rest = w[~w["keyword_hit"] & (w["abstract"].fillna("").str.len() > 50)].sample(200, random_state=7)
    sample = gpd.GeoDataFrame(pd.concat([hits, rest]), crs=w.crs).drop_duplicates("anumber")
    out = ROOT / "data/interim/wamex_full_abstracts.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["anumber"] for l in out.open()} if out.exists() else set()
    with out.open("a") as f:
        for _, r in sample.iterrows():
            a = int(r["anumber"])
            if a in done:
                continue
            url = f"https://wamex.dmp.wa.gov.au/WAMEX/ExternalTool/CreateReportAbstractDialog?aNumber={a}"
            try:
                s = urllib.request.urlopen(url, timeout=60).read().decode("utf8", "ignore")
                t = re.sub(r"\s+", " ", html.unescape(re.sub(r"<(script|style)[^>]*>.*?</\1>|<[^>]+>", " ", s, flags=re.S))).strip()
            except Exception as e:
                t = f"ERROR {e}"
            c = r.geometry.centroid
            f.write(json.dumps({"anumber": a, "keyword_hit": bool(r["keyword_hit"]), "year": r["report_year"],
                                "lon": round(c.x, 4), "lat": round(c.y, 4), "text": t}) + "\n")
            f.flush()
            time.sleep(1)
    print("hecho")


if __name__ == "__main__":
    import pandas as pd
    main()

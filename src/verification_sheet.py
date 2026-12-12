"""Semana 4: hoja de verificación humana + línea base por palabras clave.

Crea data/eval/verification_sheet.csv con 60 informes (40 con palabras clave y 20 sin
ellas, al azar). Un geólogo rellena la columna human_label leyendo el resumen original
(enlace incluido), SIN mirar la respuesta de Claude, para no sesgarse. Después,
src/evaluate_llm.py compara Claude y la regla de palabras clave con esas etiquetas.

Etiquetas: observed_lithium_mineralisation | pegmatite_no_lithium_info |
           lithium_target_only | no_relevant_evidence
"""
import csv
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LI_MIN = re.compile(r"spodumene|lepidolite|petalite|amblygonite|zinnwaldite|li2o|\bli\b.{0,20}(ppm|%)", re.I)


def keyword_rule(text: str) -> str:
    """Línea base deliberadamente simple, para saber si el LLM aporta algo."""
    t = text.lower()
    if LI_MIN.search(t):
        return "observed_lithium_mineralisation"
    if "pegmatit" in t:
        return "pegmatite_no_lithium_info"
    if "lithium" in t:
        return "lithium_target_only"
    return "no_relevant_evidence"


def main() -> None:
    rows = [json.loads(l) for l in (ROOT / "data/interim/wamex_full_abstracts.jsonl").open()]
    rows = [r for r in rows if not r["text"].startswith("ERROR")]
    rnd = random.Random(11)
    hits = [r for r in rows if r["keyword_hit"]]
    rest = [r for r in rows if not r["keyword_hit"]]
    pick = rnd.sample(hits, min(40, len(hits))) + rnd.sample(rest, min(20, len(rest)))
    rnd.shuffle(pick)
    out = ROOT / "data/eval/verification_sheet.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["anumber", "wamex_link", "abstract_excerpt", "human_label", "human_notes"])
        for r in pick:
            link = f"https://wamex.dmp.wa.gov.au/Wamex/Search/ReportDetails?ANumber={r['anumber']}"
            w.writerow([r["anumber"], link, r["text"][:1500], "", ""])
    base = {r["anumber"]: keyword_rule(r["text"]) for r in rows}
    (ROOT / "data/interim/keyword_baseline.json").write_text(json.dumps(base))
    print(f"Hoja de verificación: {out} ({len(pick)} informes)")


if __name__ == "__main__":
    main()

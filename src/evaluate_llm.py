"""Semana 4: ¿aporta algo Claude frente a una regla de palabras clave?

Compara, contra las etiquetas humanas de data/eval/verification_sheet.csv:
  - la regla de palabras clave (data/interim/keyword_baseline.json)
  - la extracción de Claude (data/processed/wamex_llm.jsonl)

Métricas: exactitud en 4 clases y precisión/recall de la clase que importa para el mapa
("observed_lithium_mineralisation"). Solo usa filas con human_label relleno; si no hay
ninguna, se detiene: sin verificación humana no se publica ninguna cifra.
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POS = "observed_lithium_mineralisation"
CLASSES = {POS, "pegmatite_no_lithium_info", "lithium_target_only", "no_relevant_evidence"}


def scores(pairs: list) -> dict:
    n = len(pairs)
    tp = sum(1 for h, p in pairs if h == POS and p == POS)
    fp = sum(1 for h, p in pairs if h != POS and p == POS)
    fn = sum(1 for h, p in pairs if h == POS and p != POS)
    return {
        "n": n,
        "accuracy_4class": round(sum(h == p for h, p in pairs) / n, 3) if n else None,
        "precision_li": round(tp / (tp + fp), 3) if tp + fp else None,
        "recall_li": round(tp / (tp + fn), 3) if tp + fn else None,
    }


def main() -> None:
    sheet = list(csv.DictReader((ROOT / "data/eval/verification_sheet.csv").open()))
    human = {r["anumber"]: r["human_label"].strip() for r in sheet if r["human_label"].strip()}
    bad = {a: l for a, l in human.items() if l not in CLASSES}
    if bad:
        sys.exit(f"Etiquetas no válidas: {bad}")
    if not human:
        sys.exit("Sin etiquetas humanas todavía: rellena human_label en data/eval/verification_sheet.csv")

    base = json.loads((ROOT / "data/interim/keyword_baseline.json").read_text())
    llm_path = ROOT / "data/processed/wamex_llm.jsonl"
    llm = {}
    if llm_path.exists():
        for line in llm_path.open():
            r = json.loads(line)
            if r.get("status") == "ai_extracted":
                llm[str(r["anumber"])] = r["lithium_evidence"]

    result = {"keyword_rule": scores([(h, base[a]) for a, h in human.items() if a in base])}
    if llm:
        both = [a for a in human if a in llm]
        result["claude"] = scores([(human[a], llm[a]) for a in both])
        result["keyword_rule_same_rows"] = scores([(human[a], base[a]) for a in both if a in base])
    else:
        result["claude"] = "pendiente: aún no se ha ejecutado llm_extract.py collect"

    out = ROOT / "reports/week4_eval.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

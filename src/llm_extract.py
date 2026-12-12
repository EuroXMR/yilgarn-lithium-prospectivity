"""Semana 4: Claude lee resúmenes de informes WAMEX y extrae evidencia de litio estructurada.

- Modelo: claude-opus-5-5, esfuerzo bajo. Se usa la Batch API (50 % más barata, asíncrona).
- Salida forzada a un esquema JSON (structured outputs): todas las respuestas son comparables.
- Tope de gasto: antes de enviar se estima el coste. Si supera BUDGET_USD, no se envía nada.
- Cada registro queda marcado como "ai_extracted". Solo pasa a "verified" cuando un geólogo
  lo revisa en data/eval/verification_sheet.csv.

Uso:
  .venv/bin/python src/llm_extract.py estimate   # sin llamar a la API: cuenta y coste estimado
  .venv/bin/python src/llm_extract.py submit     # envía el lote si cabe en el presupuesto
  .venv/bin/python src/llm_extract.py collect    # recoge resultados -> data/processed/wamex_llm.jsonl
Requiere ANTHROPIC_API_KEY (o `ant auth login`) en el entorno.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IN = ROOT / "data/interim/wamex_full_abstracts.jsonl"
OUT = ROOT / "data/processed/wamex_llm.jsonl"
STATE = ROOT / "data/interim/llm_batch_id.txt"
MODEL = "claude-opus-5-5"
BUDGET_USD = 5.00
# Precio Batch API (50 % de la tarifa estándar de Claude Opus 5.5: 4 $ / 20 $ por millón).
IN_PRICE, OUT_PRICE = 2.0 / 1e6, 10.0 / 1e6
MAX_TOKENS = 3000
EST_OUTPUT_TOKENS = 700  # respuesta JSON + razonamiento breve a esfuerzo bajo (estimación prudente)

SYSTEM = """You are a careful exploration geologist reading the abstract of a mineral exploration report from Western Australia (WAMEX open file).
Extract ONLY what the text states about lithium-caesium-tantalum (LCT) pegmatite evidence. Never infer beyond the text.
Definitions:
- observed_lithium_mineralisation: the text reports lithium minerals (spodumene, lepidolite, petalite, amblygonite, zinnwaldite...) or lithium assays (Li, Li2O) actually found.
- pegmatite_no_lithium_info: pegmatites are described but nothing about lithium is reported.
- lithium_target_only: lithium is only a target, idea or commodity of interest, with no reported finding.
- no_relevant_evidence: none of the above.
If a Li2O percentage is explicitly stated, give the highest one; otherwise -1.
evidence_quote must be copied verbatim from the text (max 200 characters), or "" if there is no evidence."""

SCHEMA = {
    "type": "object",
    "properties": {
        "lithium_evidence": {"type": "string", "enum": ["observed_lithium_mineralisation", "pegmatite_no_lithium_info",
                                                        "lithium_target_only", "no_relevant_evidence"]},
        "lithium_minerals": {"type": "array", "items": {"type": "string"}},
        "pegmatite_mentioned": {"type": "boolean"},
        "tantalum_or_tin_mentioned": {"type": "boolean"},
        "best_li2o_pct": {"type": "number"},
        "prospect_names": {"type": "array", "items": {"type": "string"}},
        "evidence_quote": {"type": "string"},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": ["lithium_evidence", "lithium_minerals", "pegmatite_mentioned", "tantalum_or_tin_mentioned",
                 "best_li2o_pct", "prospect_names", "evidence_quote", "confidence"],
    "additionalProperties": False,
}


def load() -> list:
    rows = [json.loads(l) for l in IN.open()]
    return [r for r in rows if not r["text"].startswith("ERROR")]


def params(r: dict) -> dict:
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "system": SYSTEM,
        "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        "messages": [{"role": "user", "content": f"WAMEX report A{r['anumber']}:\n\n{r['text'][:12000]}"}],
    }


def estimate(rows: list) -> float:
    # Aproximación conservadora: ~3,5 caracteres por token, más el sistema y el esquema.
    sys_tokens = (len(SYSTEM) + len(json.dumps(SCHEMA))) / 3.5
    in_tok = sum(len(r["text"][:12000]) / 3.5 + sys_tokens + 30 for r in rows)
    out_tok = EST_OUTPUT_TOKENS * len(rows)
    return in_tok * IN_PRICE + out_tok * OUT_PRICE


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "estimate"
    rows = load()
    cost = estimate(rows)
    print(f"{len(rows)} informes · coste estimado {cost:.2f} USD (tope {BUDGET_USD:.2f} USD)")
    if cmd == "estimate":
        return

    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    client = anthropic.Anthropic()
    if cmd == "submit":
        if cost > BUDGET_USD:
            sys.exit("Por encima del presupuesto: no se envía nada. Reduce la muestra.")
        batch = client.messages.batches.create(requests=[
            Request(custom_id=f"A{r['anumber']}", params=MessageCreateParamsNonStreaming(**params(r))) for r in rows
        ])
        STATE.write_text(batch.id)
        print("Lote enviado:", batch.id)
    elif cmd == "collect":
        batch_id = STATE.read_text().strip()
        batch = client.messages.batches.retrieve(batch_id)
        if batch.processing_status != "ended":
            sys.exit(f"Todavía procesando: {batch.request_counts}")
        meta = {f"A{r['anumber']}": r for r in rows}
        spent_in = spent_out = 0
        with OUT.open("w") as f:
            for res in client.messages.batches.results(batch_id):
                base = {k: meta[res.custom_id][k] for k in ("anumber", "keyword_hit", "year", "lon", "lat")}
                if res.result.type != "succeeded":
                    f.write(json.dumps({**base, "status": res.result.type}) + "\n")
                    continue
                msg = res.result.message
                spent_in += msg.usage.input_tokens
                spent_out += msg.usage.output_tokens
                if msg.stop_reason == "refusal":
                    f.write(json.dumps({**base, "status": "refusal"}) + "\n")
                    continue
                text = next((b.text for b in msg.content if b.type == "text"), "{}")
                f.write(json.dumps({**base, "status": "ai_extracted", **json.loads(text)}) + "\n")
        print(f"Coste real: {spent_in * IN_PRICE + spent_out * OUT_PRICE:.2f} USD "
              f"({spent_in:,} tokens de entrada, {spent_out:,} de salida)")


if __name__ == "__main__":
    main()

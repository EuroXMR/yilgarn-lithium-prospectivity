"""Semana 5: modelos base y validación espacial por bloques.

Modelos:
  1. Una sola regla: distancia al contacto granito-greenstone (lo "obvio").
  2. Pesos de evidencia (WofE) con capas binarias clásicas.
  3. Regresión logística regularizada con todas las variables (imputación + indicador de falta).
  4. La misma logística sin variables de densidad de muestreo (control del sesgo de búsqueda).

Validación: validación cruzada por bloques de 50 km (GroupKFold, 5 particiones), así ningún
yacimiento "se ve" a sí mismo desde una celda vecina. Se compara con una CV aleatoria para
medir cuánto infla la fuga espacial.

Métricas fuera de muestra: ROC AUC, average precision, y captura: % de celdas con litio
que caen en el 5 % / 10 % del área mejor puntuada.
"""
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
REP = ROOT / "reports"
SEED = 7
warnings.filterwarnings("ignore", category=FutureWarning)

GEOLOGY = ["dist_contact_km", "dist_granite_km", "dist_greenstone_km", "dist_fault_km",
           "dist_major_fault_km", "greenstone_frac_5km", "granite_frac_5km", "fault_density_5km",
           "in_greenstone", "in_granitoid", "host_ultramafic", "host_mafic", "host_sedimentary",
           "host_felsic_volcanic"]
GEOPHYS = ["mag_tmi_rtp", "mag_tmi_rtp_1vd", "grav_cscba", "grav_cscba_1vd", "rad_k", "rad_th",
           "rad_u", "rad_th_k", "rad_u_th", "rad_u_k", "mag_1vd_roughness_5km"]
GEOCHEM = ["geochem_max_li_5km", "geochem_max_cs_5km", "geochem_max_rb_5km", "geochem_max_ta_5km",
           "geochem_max_sn_5km", "geochem_min_k_rb_5km"]
SAMPLING = ["geochem_n_5km"]


def prep(d: pd.DataFrame, cols: list, flags: bool) -> np.ndarray:
    """flags=True añade indicadores de 'sin muestras'. Ojo: codifican DÓNDE se muestreó."""
    X = d[cols].copy()
    for c in GEOCHEM:
        if c in cols:
            X[c] = np.log1p(X[c].clip(lower=0))
            if flags:
                X[c + "_missing"] = X[c].isna().astype(int)
    for c in ("rad_th_k", "rad_u_k", "rad_u_th", "dist_contact_km", "dist_fault_km",
              "dist_major_fault_km", "dist_granite_km", "dist_greenstone_km", "geochem_n_5km"):
        if c in cols:
            X[c] = np.log1p(X[c].clip(lower=0))
    return X.to_numpy(dtype=float)


def logistic():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))


def capture(y, s, frac):
    k = int(len(s) * frac)
    top = np.argsort(-s)[:k]
    return y[top].sum() / y.sum()


def metrics(y, s) -> dict:
    return {"roc_auc": round(roc_auc_score(y, s), 3),
            "avg_precision": round(average_precision_score(y, s), 4),
            "capture_top5": round(capture(y, s, .05), 3),
            "capture_top10": round(capture(y, s, .10), 3)}


def wofe_layers(d: pd.DataFrame) -> pd.DataFrame:
    rough_q = d["mag_1vd_roughness_5km"].quantile(.75)
    return pd.DataFrame({
        "near_contact_2km": d["dist_contact_km"] <= 2,
        "in_greenstone": d["in_greenstone"] == 1,
        "mafic_or_ultramafic_host": (d["host_mafic"] + d["host_ultramafic"]) > 0,
        "near_fault_2km": d["dist_fault_km"] <= 2,
        "mag_rough_top25": d["mag_1vd_roughness_5km"] >= rough_q,
    }).astype(int)


def wofe_fit(B: pd.DataFrame, y: np.ndarray) -> dict:
    w = {}
    for c in B:
        b = B[c].to_numpy()
        p1 = ((b == 1) & (y == 1)).sum() + .5, ((b == 1) & (y == 0)).sum() + .5
        p0 = ((b == 0) & (y == 1)).sum() + .5, ((b == 0) & (y == 0)).sum() + .5
        n1, n0 = y.sum() + 1, (1 - y).sum() + 1
        w[c] = (np.log((p1[0] / n1) / (p1[1] / n0)), np.log((p0[0] / n1) / (p0[1] / n0)))
    return w


def wofe_score(B: pd.DataFrame, w: dict) -> np.ndarray:
    return sum(np.where(B[c] == 1, w[c][0], w[c][1]) for c in B)


def main() -> None:
    d = pd.read_parquet(ROOT / "data/processed/grid_features_wk3.parquet")
    d = d[d["target_C"] == 0].reset_index(drop=True)   # celdas solo-objetivo: ni positivo ni negativo
    y = d["label"].to_numpy()
    groups = d["block"].to_numpy()
    B = wofe_layers(d)

    sets = {
        "logistic_all": GEOLOGY + GEOPHYS + GEOCHEM + SAMPLING,
        "logistic_no_sampling": GEOLOGY + GEOPHYS + GEOCHEM,
        "logistic_geology_only": GEOLOGY,
    }
    Xs = {k: prep(d, v, flags=(k == "logistic_all")) for k, v in sets.items()}

    def run(splitter, split_groups):
        oof = {k: np.zeros(len(d)) for k in ["contact_only", "wofe", *sets]}
        for tr, te in splitter.split(d, y, split_groups):
            oof["contact_only"][te] = -d["dist_contact_km"].to_numpy()[te]
            w = wofe_fit(B.iloc[tr], y[tr])
            oof["wofe"][te] = wofe_score(B.iloc[te], w)
            for k, X in Xs.items():
                m = logistic().fit(X[tr], y[tr])
                # rangos por partición: las escalas de distintas particiones no se mezclan
                oof[k][te] = pd.Series(m.predict_proba(X[te])[:, 1]).rank(pct=True).to_numpy()
        return oof

    # bloques: GroupKFold reparte los 48 bloques; se baraja el orden con semilla fija
    rng = np.random.default_rng(SEED)
    perm = {g: i for i, g in enumerate(rng.permutation(np.unique(groups)))}
    gkey = np.array([perm[g] for g in groups])
    oof_block = run(GroupKFold(n_splits=5), gkey)
    oof_random = run(StratifiedKFold(5, shuffle=True, random_state=SEED), None)

    res = {"n_cells": int(len(d)), "n_positive": int(y.sum()), "n_blocks": int(len(perm)),
           "block_cv": {k: metrics(y, s) for k, s in oof_block.items()},
           "random_cv": {k: metrics(y, s) for k, s in oof_random.items()}}
    # IC 95 % por bootstrap de bloques (los bloques, no las celdas, son la unidad independiente)
    blocks = np.unique(groups); idx_by_block = {b: np.where(groups == b)[0] for b in blocks}
    rb = np.random.default_rng(SEED); ci = {k: {"roc_auc": [], "capture_top10": []} for k in oof_block}
    for _ in range(300):
        idx = np.concatenate([idx_by_block[b] for b in rb.choice(blocks, len(blocks))])
        if y[idx].sum() < 5:
            continue
        for k, s in oof_block.items():
            ci[k]["roc_auc"].append(roc_auc_score(y[idx], s[idx]))
            ci[k]["capture_top10"].append(capture(y[idx], s[idx], .10))
    res["block_cv_ci95"] = {k: {m: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
                                for m, v in mm.items()} for k, mm in ci.items()}
    w_all = wofe_fit(B, y)
    res["wofe_weights"] = {c: {"W+": round(a, 2), "W-": round(b, 2), "contrast": round(a - b, 2)}
                           for c, (a, b) in w_all.items()}
    full = logistic().fit(Xs["logistic_no_sampling"], y)
    names = list(pd.DataFrame(columns=sets["logistic_no_sampling"]).columns)
    coefs = pd.Series(full[-1].coef_[0], index=names).sort_values(key=abs, ascending=False)
    res["logistic_top_coefficients"] = {k: round(v, 3) for k, v in coefs.head(10).items()}
    (REP / "week5_results.json").write_text(json.dumps(res, indent=2))

    # Curva de captura (fuera de muestra, por bloques)
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=150)
    fig.patch.set_facecolor("#070707"); ax.set_facecolor("#070707")
    frac = np.linspace(0, 1, 201)
    style = {"logistic_no_sampling": ("#e8a33d", "Logistic, all evidence (no sampling density)", 2.4),
             "wofe": ("#5fbf7a", "Weights of evidence, 5 layers", 1.8),
             "contact_only": ("#5b8def", "Distance to granite–greenstone contact only", 1.8)}
    for k, (c, lab, lw) in style.items():
        order = np.argsort(-oof_block[k])
        cum = np.concatenate([[0], np.cumsum(y[order]) / y.sum()])
        xs = np.arange(len(cum)) / (len(cum) - 1)
        ax.plot(xs * 100, cum * 100, color=c, lw=lw, label=lab)
    ax.plot([0, 100], [0, 100], color="#555", lw=1, ls="--", label="Random")
    ax.set_xlim(0, 40); ax.set_ylim(0, 100)
    ax.set_xlabel("Share of study area searched, best-ranked first (%)", color="#cfcac1")
    ax.set_ylabel("Share of held-out lithium cells found (%)", color="#cfcac1")
    ax.tick_params(colors="#9a968e"); [s.set_color("#333") for s in ax.spines.values()]
    ax.grid(color="#1c1c1c"); leg = ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    [t.set_color("#e7e3dc") for t in leg.get_texts()]
    # sin título: el pie de figura de la web lo explica
    fig.tight_layout(); fig.savefig(REP / "week5_capture.png", facecolor=fig.get_facecolor())

    # Mapa fuera de muestra (rango percentil), para la vista previa web
    d["oof"] = oof_block["logistic_no_sampling"]
    grid = d.pivot_table(index="iy", columns="ix", values="oof")
    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    fig.patch.set_facecolor("#070707"); ax.set_facecolor("#070707")
    ax.imshow(grid.values, origin="lower", cmap="inferno", interpolation="nearest")
    ax.set_axis_off(); fig.tight_layout(pad=0)
    fig.savefig(REP / "week5_oof_map.png", facecolor="#070707")
    print(json.dumps({k: res[k] for k in ("block_cv", "random_cv", "block_cv_ci95")}))
    print(json.dumps(res["wofe_weights"], indent=1)); print(res["logistic_top_coefficients"])


if __name__ == "__main__":
    main()

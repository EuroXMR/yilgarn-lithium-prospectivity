"""Semana 6: gradient boosting, explicaciones SHAP y mapa de incertidumbre.

Regla anunciada en la semana 5: el boosting solo se publica si supera a la línea base de pesos de
evidencia (WofE, 5 capas) en los MISMOS bloques de 50 km. Si no, se publica WofE. En la misma
ejecución se probaron 3 candidatos (2 boosting + media WofE/boosting): riesgo leve de comparación
múltiple, declarado en el informe.

Variantes de boosting:
  gbm_geo_geophys : geología + geofísica (cobertura completa, sin huecos de muestreo)
  gbm_all_imputed : + geoquímica imputada a la mediana (sin dejar que el árbol lea "no hay muestra")

Comparación: bootstrap emparejado por bloques -> P(modelo > WofE) en AUC y en captura 10 %.
Incertidumbre: 30 modelos entrenados en remuestreos de bloques; dispersión (IQR) del percentil de
cada celda. Explicaciones: SHAP (TreeExplainer) global y top-3 factores por celda en el 5 % superior.
"""
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from model_wk5 import GEOCHEM, GEOLOGY, GEOPHYS, SEED, capture, metrics, prep, wofe_fit, wofe_layers, wofe_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
REP = ROOT / "reports"
BG, INK, MUTE = "#070707", "#efece6", "#9a968e"

NICE = {
    "dist_contact_km": "Distance to granite–greenstone contact", "dist_granite_km": "Distance to granite",
    "dist_greenstone_km": "Distance to greenstone", "dist_fault_km": "Distance to fault",
    "dist_major_fault_km": "Distance to major fault", "greenstone_frac_5km": "Greenstone within 5 km",
    "granite_frac_5km": "Granite within 5 km", "fault_density_5km": "Fault density within 5 km",
    "in_greenstone": "In greenstone", "in_granitoid": "In granite", "host_ultramafic": "Ultramafic host",
    "host_mafic": "Mafic host", "host_sedimentary": "Sedimentary host", "host_felsic_volcanic": "Felsic volcanic host",
    "mag_tmi_rtp": "Magnetic intensity (RTP)", "mag_tmi_rtp_1vd": "Magnetic 1st vertical derivative",
    "grav_cscba": "Gravity (Bouguer)", "grav_cscba_1vd": "Gravity 1st vertical derivative",
    "rad_k": "Radiometric K", "rad_th": "Radiometric Th", "rad_u": "Radiometric U", "rad_th_k": "Th/K ratio",
    "rad_u_th": "U/Th ratio", "rad_u_k": "U/K ratio", "mag_1vd_roughness_5km": "Magnetic roughness (5 km)",
    "geochem_max_li_5km": "Max Li in samples (5 km)", "geochem_max_cs_5km": "Max Cs in samples (5 km)",
    "geochem_max_rb_5km": "Max Rb in samples (5 km)", "geochem_max_ta_5km": "Max Ta in samples (5 km)",
    "geochem_max_sn_5km": "Max Sn in samples (5 km)", "geochem_min_k_rb_5km": "Min K/Rb in samples (5 km)",
}


def gbm():
    return HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=250, max_depth=3, min_samples_leaf=300, l2_regularization=1.0,
        max_features=0.6, class_weight="balanced", random_state=SEED)


def pct(a):
    return pd.Series(a).rank(pct=True).to_numpy()


def dark(ax, fig):
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    ax.tick_params(colors=MUTE); [s.set_color("#333") for s in ax.spines.values()]


def main() -> None:
    d = pd.read_parquet(ROOT / "data/processed/grid_features_wk3.parquet")
    d = d[d["target_C"] == 0].reset_index(drop=True)
    y = d["label"].to_numpy()
    groups = d["block"].to_numpy()
    B = wofe_layers(d)

    feats = {"gbm_geo_geophys": GEOLOGY + GEOPHYS, "gbm_all_imputed": GEOLOGY + GEOPHYS + GEOCHEM}
    X = {k: prep(d, v, flags=False) for k, v in feats.items()}
    imp = SimpleImputer(strategy="median")
    X["gbm_all_imputed"] = imp.fit_transform(X["gbm_all_imputed"])  # mediana global: no codifica muestreo por celda

    rng = np.random.default_rng(SEED)
    perm = {g: i for i, g in enumerate(rng.permutation(np.unique(groups)))}   # mismos pliegues que semana 5
    gkey = np.array([perm[g] for g in groups])
    oof = {k: np.zeros(len(d)) for k in ["wofe", *feats]}
    for tr, te in GroupKFold(n_splits=5).split(d, y, gkey):
        oof["wofe"][te] = pct(wofe_score(B.iloc[te], wofe_fit(B.iloc[tr], y[tr])))
        for k in feats:
            oof[k][te] = pct(gbm().fit(X[k][tr], y[tr]).predict_proba(X[k][te])[:, 1])
    oof["ensemble_wofe_gbm"] = (oof["wofe"] + oof["gbm_geo_geophys"]) / 2
    res = {"block_cv": {k: metrics(y, s) for k, s in oof.items()}}

    # bootstrap emparejado por bloques
    blocks = np.unique(groups); by = {b: np.where(groups == b)[0] for b in blocks}
    rb = np.random.default_rng(SEED + 1)
    wins = {k: {"auc": 0, "cap10": 0} for k in oof if k != "wofe"}; ci = {k: [] for k in oof}; n_ok = 0
    for _ in range(500):
        idx = np.concatenate([by[b] for b in rb.choice(blocks, len(blocks))])
        if y[idx].sum() < 5:
            continue
        n_ok += 1
        base_auc, base_cap = roc_auc_score(y[idx], oof["wofe"][idx]), capture(y[idx], oof["wofe"][idx], .1)
        ci["wofe"].append(base_cap)
        for k in wins:
            a, c = roc_auc_score(y[idx], oof[k][idx]), capture(y[idx], oof[k][idx], .1)
            ci[k].append(c)
            wins[k]["auc"] += a > base_auc; wins[k]["cap10"] += c > base_cap
    res["p_beats_wofe"] = {k: {m: round(v / n_ok, 3) for m, v in w.items()} for k, w in wins.items()}
    res["capture10_ci95"] = {k: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)] for k, v in ci.items()}

    # Regla de publicación
    best = max(wins, key=lambda k: res["block_cv"][k]["capture_top10"])
    ships = (res["p_beats_wofe"][best]["cap10"] >= .8 and res["p_beats_wofe"][best]["auc"] >= .8)
    res["decision"] = {"candidate": best, "ships": bool(ships),
                       "rule": "ship only if P(beats WofE) >= 0.8 on both AUC and top-10% capture (paired block bootstrap)"}

    # Modelo final de boosting (todas las celdas) + SHAP
    k = "gbm_geo_geophys"
    names = feats[k]
    final = gbm().fit(X[k], y)
    expl = shap.TreeExplainer(final)
    samp = np.random.default_rng(SEED).choice(len(d), 6000, replace=False)
    sv = expl.shap_values(X[k][samp])
    sv = sv[1] if isinstance(sv, list) else sv
    imp_g = pd.Series(np.abs(sv).mean(0), index=names).sort_values(ascending=False)
    res["shap_global_top10"] = {NICE[n]: round(float(v), 3) for n, v in imp_g.head(10).items()}

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150); dark(ax, fig)
    top = imp_g.head(10)[::-1]
    ax.barh([NICE[n] for n in top.index], top.values, color="#e8a33d")
    ax.set_xlabel("Mean |SHAP| (log-odds)", color="#cfcac1"); ax.tick_params(axis="y", colors=INK)
    ax.set_title("What drives the boosted model (geology + geophysics)", color=INK, fontsize=11)
    fig.tight_layout(); fig.savefig(REP / "week6_shap.png", facecolor=BG); plt.close(fig)

    # Incertidumbre: 30 modelos en remuestreos de bloques
    ru = np.random.default_rng(SEED + 2); preds_w, preds_g = [], []
    for _ in range(30):
        idx = np.concatenate([by[b] for b in ru.choice(blocks, len(blocks))])
        preds_w.append(pct(wofe_score(B, wofe_fit(B.iloc[idx], y[idx]))))
        preds_g.append(pct(gbm().fit(X[k][idx], y[idx]).predict_proba(X[k])[:, 1]))
    W, G = np.array(preds_w), np.array(preds_g)
    d["score_wofe"] = np.median(W, 0); d["score_gbm"] = np.median(G, 0)
    d["unc_wofe"] = np.percentile(W, 75, 0) - np.percentile(W, 25, 0)
    d["unc_gbm"] = np.percentile(G, 75, 0) - np.percentile(G, 25, 0)
    E = (W + G) / 2
    d["score_ens"] = np.median(E, 0); d["unc_ens"] = np.percentile(E, 75, 0) - np.percentile(E, 25, 0)
    pub = {"ensemble_wofe_gbm": "ens", "gbm_geo_geophys": "gbm"}.get(best, "wofe") if ships else "wofe"
    d["score"] = pct(d[f"score_{pub}"]); d["uncertainty"] = d[f"unc_{pub}"]
    d["agree_top10"] = ((d["score_wofe"] >= .9) & (d["score_gbm"] >= .9)).astype(int)
    res["uncertainty"] = {"published_model": pub,
                          "median_iqr_all": round(float(d["uncertainty"].median()), 3),
                          "median_iqr_top10": round(float(d.loc[d.score >= .9, "uncertainty"].median()), 3),
                          "share_top10_both_models_agree": round(float(d.agree_top10.sum() / (d.score >= .9).sum()), 3)}

    # Top-3 factores SHAP por celda en el 5 % superior (para el mapa interactivo de la semana 7)
    hi = np.where(d["score"] >= .95)[0]
    svh = expl.shap_values(X[k][hi]); svh = svh[1] if isinstance(svh, list) else svh
    drivers = []
    for row in svh:
        o = np.argsort(-row)[:3]
        drivers.append("; ".join(f"{NICE[names[j]]} (+{row[j]:.2f})" for j in o if row[j] > 0))
    d["top_drivers_gbm"] = ""
    d.loc[hi, "top_drivers_gbm"] = drivers
    keep = ["ix", "iy", "x", "y", "block", "label", "score_wofe", "score_gbm", "score_ens", "unc_wofe", "unc_gbm", "unc_ens",
            "score", "uncertainty", "agree_top10", "top_drivers_gbm"]
    d[keep].to_parquet(ROOT / "data/processed/prospectivity_wk6.parquet")

    # Mapas: puntuación e incertidumbre
    for col, cmap, fn, title in [("score", "inferno", "week6_score_map.png", "Prospectivity percentile"),
                                 ("uncertainty", "viridis", "week6_uncertainty_map.png", "Uncertainty (IQR of percentile, 30 block resamples)")]:
        grid = d.pivot_table(index="iy", columns="ix", values=col)
        fig, ax = plt.subplots(figsize=(8, 6.4), dpi=150); dark(ax, fig)
        im = ax.imshow(grid.values, origin="lower", cmap=cmap, interpolation="nearest")
        ax.set_axis_off(); ax.set_title(title, color=INK, fontsize=11)
        cb = fig.colorbar(im, ax=ax, fraction=.035, pad=.02); cb.ax.tick_params(colors=MUTE)
        fig.tight_layout(); fig.savefig(REP / fn, facecolor=BG); plt.close(fig)

    (REP / "week6_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

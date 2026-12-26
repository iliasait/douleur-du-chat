"""Mesures, calibration de Platt, bootstrap par chat."""
from __future__ import annotations
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold

PREVALENCES = (0.01, 0.05, 0.20)
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def platt_et_seuil(z, y):
    c = LogisticRegression(alpha=1e-4).fit(z[:, None], y)
    a, b = float(c.coef_[0, 0]), float(c.intercept_[0])
    fpr, tpr, s = roc_curve(y, sig(a * z + b))
    return a, b, float(min(s[np.argmax(tpr - fpr)], 1.0))


def predire_pli(fabrique, X, y, g, Xt):
    """Calibration et seuil appris sur des prédictions internes hors pli, groupées par chat."""
    oof = np.zeros(len(y))
    for a, b in GroupKFold(5).split(X, y, g):
        oof[b] = fabrique().ajuster(X[a], y[a], g[a]).logit(X[b])
    a, b, s = platt_et_seuil(oof, y)
    z = fabrique().ajuster(X, y, g).logit(Xt)
    return sig(a * z + b), np.full(len(Xt), s), z


def vpp(se, sp, prev):
    d = se * prev + (1 - sp) * (1 - prev)
    return se * prev / d if d > 0 else np.nan


def vpn(se, sp, prev):
    d = (1 - se) * prev + sp * (1 - prev)
    return sp * (1 - prev) / d if d > 0 else np.nan


def ece(y, p, n=10):
    """Erreur de calibration attendue, classes de même effectif."""
    return float(sum(len(i) * abs(y[i].mean() - p[i].mean()) for i in np.array_split(np.argsort(p), n)) / len(y))


def mesures(y, p, s, g=None, complet=True):
    d = p >= s
    se, sp = d[y == 1].mean(), 1 - d[y == 0].mean()
    r = {"auc": roc_auc_score(y, p), "sensibilite": se, "specificite": sp, "exactitude": (d == y).mean(),
         "exactitude_equilibree": (se + sp) / 2, "brier": ((p - y) ** 2).mean(), "ece": ece(y, p)}
    for q in PREVALENCES:
        r[f"vpp_{int(q*100)}"], r[f"vpn_{int(q*100)}"] = vpp(se, sp, q), vpn(se, sp, q)
    if complet:
        z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        c = LogisticRegression(alpha=1e-6).fit(z[:, None], y)
        r["cal_pente"], r["cal_ordonnee"] = c.coef_[0, 0], c.intercept_[0]
    return {k: float(v) for k, v in r.items()}


def tirages(g, n=2000, graine=0):
    rng = np.random.default_rng(graine)
    u = np.unique(g); idx = {c: np.flatnonzero(g == c) for c in u}
    for _ in range(n):
        yield np.concatenate([idx[c] for c in rng.choice(u, len(u))])


def intervalles(y, p, s, g, n=2000):
    b = [mesures(y[i], p[i], s[i]) for i in tirages(g, n)]
    m = mesures(y, p, s)
    return {k: [m[k], *np.nanpercentile([x[k] for x in b], [2.5, 97.5]).tolist()] for k in m}


def par_chat(y, p, g, seuil=0.5):
    e = [((p[g == c] >= seuil) == y[g == c]).mean() for c in np.unique(g)]
    return float(np.mean(e)), float(np.std(e))

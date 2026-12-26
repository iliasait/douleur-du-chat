"""Addenda 9 et 10. python -m src.hypotheses -> results/hypotheses.json"""
import json, os, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.metrics import roc_auc_score as auc, roc_curve
from sklearn.model_selection import GroupKFold
from .donnees import RACINE
from .modeles import MODELES
from .neutres import A2, _neutres_app
from .usages import donnees
from .vision import pose

TIR, COUV = 12, 0.70
lacet = lambda X: pose(X)[1]


class SansLacet:
    """A2 sur des formes dont l'effet linéaire et quadratique du lacet (appris sur les neutres) est retiré."""
    def __init__(self):
        from .bout_en_bout import ref_neutre
        from .geometrie import aligner
        self.ref, self.al = ref_neutre(), aligner; N = _neutres_app(); l = lacet(N)
        self.B = np.linalg.lstsq(np.c_[np.ones(len(l)), l, l ** 2], aligner(N, self.ref).reshape(len(N), -1), rcond=None)[0]

    def f(self, X):
        l = np.clip(lacet(X), -1, 1); return self.al(X, self.ref) - (np.c_[l, l ** 2] @ self.B[1:]).reshape(-1, 48, 2)

    def ajuster(self, X, y, g):
        self.m = A2().ajuster(self.f(X), y, g); return self

    def logit(self, X):
        return self.m.logit(self.f(X))


def scores(X, g, T, Z):
    """Scores des trois modèles, réduits à l'échelle de l'entraînement."""
    k = T != 4; y = (T[k] == 2).astype(int); S = []
    for F in (A2, MODELES["A"], SansLacet):
        m = F().ajuster(X[k], y, g[k]); o = m.logit(X[k]); S.append((m.logit(Z) - o.mean()) / o.std())
    return np.stack(S)


def seances(S, L, g, T, r):
    """Un score par séance et par usage."""
    O = {n: [] for n in ("A2 x1", "A2 x2", "A2 x3", "A2 x4", "H1 x5", "H1 toutes", "H2 sans lacet", "H3 deux modèles", "H4 poids de face")}; y = []
    for c in np.unique(g):
        for k in (2, 3, 4):
            i = np.flatnonzero((g == c) & (T == k)); v = {n: [] for n in O}
            for q in range(TIR):
                p = r.permutation(i); t = p[:3]; a = S[0, q]; w = np.exp(-(L[q, t] / .3) ** 2) + 1e-3
                v["A2 x1"].append(a[p[0]]); v["A2 x3"].append(a[t].mean()); v["A2 x2"].append(a[p[:2]].mean()); v["A2 x4"].append(a[p[:4]].mean()); v["H1 x5"].append(a[p[:5]].mean()); v["H1 toutes"].append(a[i].mean())
                v["H2 sans lacet"].append(S[2, q, t].mean()); v["H3 deux modèles"].append(S[:2, q][:, t].mean()); v["H4 poids de face"].append((a[t] * w).sum() / w.sum())
            y.append(int(k == 2)); [O[n].append(v[n]) for n in O]
    return {n: np.array(v).T for n, v in O.items()}, np.array(y)


def _pli(c):
    X, g, T, e = donnees(); r = np.random.default_rng(int(c[4:])); tr, te = np.flatnonzero(g != c), np.flatnonzero(g == c)
    def f(a, b):
        Z = X[b][None] + e[r.integers(len(e), size=(TIR, len(b)))]; P = Z.reshape(-1, 48, 2)
        return scores(X[a], g[a], T[a], P).reshape(3, TIR, len(b)), lacet(P).reshape(TIR, len(b))
    Si, Li = np.zeros((3, TIR, len(tr))), np.zeros((TIR, len(tr)))
    for a, b in GroupKFold(5).split(tr, groups=g[tr]):
        Si[:, :, b], Li[:, b] = f(tr[a], tr[b])
    I, yi = seances(Si, Li, g[tr], T[tr], r); E, y = seances(*f(tr, te), g[te], T[te], r); s = {}
    for n in I:
        fp, tp, q = roc_curve(np.tile(yi, TIR), I[n].ravel()); s[n] = float(q[1:][np.argmax((tp - fp)[1:])])
    marge = {n: float(np.quantile(np.abs(I[n] - s[n]), 1 - COUV)) for n in I}
    return s, E, marge


if __name__ == "__main__":
    t = time.time(); chats = np.unique(donnees()[1])
    with ProcessPoolExecutor(int(os.environ.get("PROC", 8))) as ex:
        R = list(ex.map(_pli, chats))
    y = np.array([1, 0, 0]); B = [np.random.default_rng(0).integers(25, size=(3000, 25))][0]; O = {}; eq = {}
    for n in R[0][1]:
        S = np.stack([x[1][n] for x in R]); s = np.array([x[0][n] for x in R]); j = ((S >= s[:, None, None]) == y).mean(1)
        eq[n] = (j[:, 0] + j[:, 1:].mean(1)) / 2
        O[n] = {"exactitude_equilibree": [float(eq[n].mean()), *np.percentile(eq[n][B].mean(1), [2.5, 97.5]).tolist()], "sensibilite": float(j[:, 0].mean()), "specificite": float(j[:, 1:].mean()),
                "auc": float(np.mean([auc(np.tile(y, 25), S[:, q].ravel()) for q in range(TIR)]))}
    for n in eq:
        d = eq[n] - eq["A2 x3"]; O[n]["gain_contre_3_photos_ic99"] = [float(d.mean()), *np.percentile(d[B].mean(1), [.5, 99.5]).tolist()]
    U = ("A2 x1", "A2 x2", "A2 x3", "A2 x4", "H1 x5")      # réglages déployés : src.reponses
    np.savez(RACINE / "results" / "hypotheses_scores.npz", S=np.stack([[x[1][n] for n in U] for x in R]), s=np.array([[x[0][n] for n in U] for x in R]), marge=np.array([[x[2][n] for n in U] for x in R]))
    # H5 : exactitude équilibrée parmi les réponses données
    tout = np.arange(25)
    for nom, u in (("H5 je ne sais pas, 3 photos", "A2 x3"), ("H6 je ne sais pas, 5 photos", "H1 x5"), ("H6 je ne sais pas, toutes", "H1 toutes")):
        S = np.stack([x[1][u] for x in R]); s = np.array([x[0][u] for x in R])[:, None, None]
        r = np.abs(S - s) >= np.array([x[2][u] for x in R])[:, None, None]; ok = ((S >= s) == y) & r
        se = lambda i: ok[i][:, :, 0].sum() / r[i][:, :, 0].sum(); sp = lambda i: ok[i][:, :, 1:].sum() / r[i][:, :, 1:].sum(); f = lambda i: (se(i) + sp(i)) / 2
        b = np.array([f(i) for i in B]); d = b - eq["A2 x3"][B].mean(1)
        O[nom] = {"exactitude_equilibree": [float(f(tout)), *np.percentile(b, [2.5, 97.5]).tolist()], "sensibilite": float(se(tout)), "specificite": float(sp(tout)),
                  "couverture": float(r.mean()), "couverture_douleur": float(r[:, :, 0].mean()), "gain_contre_3_photos_ic99": [float(f(tout) - eq["A2 x3"].mean()), *np.percentile(d, [.5, 99.5]).tolist()]}
    _, g, T, _ = donnees(); O["photos_par_seance"] = {"moyenne": float(np.mean([((g == c) & (T == k)).sum() for c in chats for k in (2, 3, 4)]))}
    (RACINE / "results" / "hypotheses.json").write_text(json.dumps(O, indent=1, ensure_ascii=False), encoding="utf-8")
    for n, v in O.items(): print(f"{n:28s}", {k: np.round(x, 3).tolist() for k, x in v.items()})
    print(f"{time.time()-t:.0f}s")

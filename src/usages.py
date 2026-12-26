"""python -m src.usages [M2|A3] : plusieurs photos, photo de référence, courbe d'apprentissage -> results/usages.json"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.metrics import roc_auc_score as auc, roc_curve
from sklearn.model_selection import GroupKFold
from .bout_en_bout import ref_neutre
from .correction import ecarts_test
from .donnees import RACINE
from .etiquettes import jeu_etiquete
from .geometrie import aligner
from .modeles import MODELES

USAGES = {"1 photo": (1, False), "3 photos": (3, False), "1 photo + référence": (1, True), "3 photos + référence": (3, True)}
TIRAGES = 20
NOM = os.environ.setdefault("MODELE", sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("M2", "A3", "M4") else "A2")
SUF = "" if NOM == "A2" else "_" + NOM


def donnees():
    X, m = jeu_etiquete(); ref = ref_neutre()
    return aligner(X, ref), m.chat.to_numpy(), m["T"].to_numpy(), ecarts_test(ref)[0]


def entrainer(X, g, T):
    k = T != 4                               # T4 n'est jamais vu à l'entraînement, comme dans le critère principal
    return MODELES[NOM]().ajuster(X[k], (T[k] == 2).astype(int), g[k])


def _pli(c):
    """Scores bruités du chat exclu et scores internes (hors pli) des autres, pour apprendre les seuils."""
    X, g, T, e = donnees(); r = np.random.default_rng(int(c[4:]))
    bruit = lambda Z: Z[None] + e[r.integers(len(e), size=(TIRAGES, len(Z)))]
    f = lambda m, Z: m.logit(bruit(Z).reshape(-1, 48, 2)).reshape(TIRAGES, len(Z))
    tr = np.flatnonzero(g != c); te = np.flatnonzero(g == c); zi = np.zeros((TIRAGES, len(tr)))
    for a, b in GroupKFold(5).split(tr, groups=g[tr]):
        zi[:, b] = f(entrainer(X[tr[a]], g[tr[a]], T[tr[a]]), X[tr[b]])
    seuils = {}
    for u, h in USAGES.items():
        s, y, _ = seances(zi, g[tr], T[tr], *h, r)
        fp, tp, q = roc_curve(np.tile(y, TIRAGES), s.ravel()); seuils[u] = float(q[1:][np.argmax((tp - fp)[1:])])
    z = f(entrainer(X[tr], g[tr], T[tr]), X[te])
    return c, seuils, {u: seances(z, g[te], T[te], *h, r)[:2] for u, h in USAGES.items()}


def seances(z, g, T, n, reference, r):
    """Un score par (chat, séance T2/T3/T4) et par tirage : moyenne de n photos, moins 3 photos de T1."""
    S, y, ch = [], [], []
    for c in np.unique(g):
        t1 = np.flatnonzero((g == c) & (T == 1))
        for k in (2, 3, 4):
            i = np.flatnonzero((g == c) & (T == k)); v = []
            for q in range(len(z)):
                a = z[q, r.choice(i, min(n, len(i)), replace=False)].mean()
                v.append(a - (z[q, r.choice(t1, min(3, len(t1)), replace=False)].mean() if reference else 0))
            S.append(v); y.append(int(k == 2)); ch.append(c)
    return np.array(S).T, np.array(y), np.array(ch)


def _courbe(a):
    n, graine = a
    X, g, T, e = donnees(); r = np.random.default_rng(1000 * n + graine); u = r.permutation(np.unique(g))
    tr, te = np.isin(g, u[:n]), np.isin(g, u[-5:]) & (T != 4)
    return n, auc(T[te] == 2, entrainer(X[tr], g[tr], T[tr]).logit(X[te] + e[r.integers(len(e), size=te.sum())]))


def main():
    t = time.time(); X, g, T, _ = donnees(); chats = np.unique(g); O = {"usages": {}}
    with ProcessPoolExecutor(int(os.environ.get("PROC", 6))) as ex:
        R = list(ex.map(_pli, chats)); C = list(ex.map(_courbe, [(n, s) for n in (5, 10, 15, 20) for s in range(30)] if NOM == "A2" else [], chunksize=5))
    rng = np.random.default_rng(0); B = [rng.integers(len(chats), size=len(chats)) for _ in range(2000)]; bruts = {}
    for u in USAGES:
        S = np.stack([x[2][u][0] for x in R]); y = R[0][2][u][1]; s = np.array([x[1][u] for x in R])      # (chat, tirage, séance)
        juste = ((S >= s[:, None, None]) == y).mean(1)                  # (chat, séance)
        se, sp = juste[:, 0], juste[:, 1:].mean(1); ex_, eq = juste.mean(1), (se + sp) / 2
        # AUC : par tirage, sur les 25 chats rééchantillonnés
        A = lambda i: np.mean([auc(np.tile(y, len(i)), S[i, q].ravel()) for q in range(0, TIRAGES, 4)])
        ic = lambda v: [float(v.mean()), *np.percentile([v[i].mean() for i in B], [2.5, 97.5]).tolist()]
        O["usages"][u] = {"sensibilite": ic(se), "specificite": ic(sp), "exactitude": ic(ex_), "exactitude_equilibree": ic(eq),
                          "auc": [float(A(np.arange(len(chats)))), *np.percentile([A(i) for i in B[:300]], [2.5, 97.5]).tolist()]}
        bruts[u] = eq; O["usages"][u]["seuil_median"] = float(np.median(s))
    O["gains_exactitude_equilibree_contre_1_photo"] = {}
    for u in list(USAGES)[1:]:
        d = bruts[u] - bruts["1 photo"]; O["gains_exactitude_equilibree_contre_1_photo"][u] = [float(d.mean()), *np.percentile([d[i].mean() for i in B], [2.5, 97.5]).tolist()]
    if C:
        O["courbe_apprentissage_auc"] = {str(n): [float(np.mean([a for k, a in C if k == n])), float(np.std([a for k, a in C if k == n]) / 30 ** .5)] for n in (5, 10, 15, 20)}
    (RACINE / "results" / f"usages{SUF}.json").write_text(json.dumps(O, indent=1, ensure_ascii=False), encoding="utf-8")
    np.savez(RACINE / "results" / f"usages_scores{SUF}.npz", chats=chats, **{f"S{i}": np.stack([x[2][u][0] for x in R]) for i, u in enumerate(USAGES)}, s=np.array([[x[1][u] for u in USAGES] for x in R]))
    for u, v in O["usages"].items(): print(f"{u:22s}", " | ".join(f"{k} {a[0]:.3f} [{a[1]:.3f} ; {a[2]:.3f}]" for k, a in v.items() if isinstance(a, list)))
    print({k: v for k, v in O.items() if k != "usages"}, f"{time.time()-t:.0f}s")


if __name__ == "__main__":
    main()

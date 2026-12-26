"""python -m src.nb_points : le nombre de repères limite-t-il la précision ? Même méthode que A2, sous-ensembles tirés au hasard."""
import json, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.metrics import roc_auc_score as auc
from sklearn.model_selection import GroupKFold
from .donnees import RACINE
from .experience import donnees
from .geometrie import aligner, procruste_generalise
from .neutres import _neutres_app


def ajuster(X, y, g, N, a=0.8, l=0.03):                  # réglages d'A2 déjà retenus, non réoptimisés ici
    A, ref = procruste_generalise(X); F = A.reshape(len(A), -1); D, W = [], []
    for c in np.unique(g):
        p, q = F[(g == c) & (y == 1)], F[(g == c) & (y == 0)]
        D.append(p.mean(0) - q.mean(0)); W += [k - k.mean(0) for k in (p, q)]
    W = np.concatenate(W); S = a * W.T @ W / len(W) + (1 - a) * np.cov(aligner(N, ref).reshape(len(N), -1).T)
    return ref, np.linalg.solve(S + l * np.trace(S) / len(S) * np.eye(len(S)), np.mean(D, 0))


def un(a):
    n, s = a; X, y, g, _ = donnees("principal"); N = _neutres_app(); r = np.random.default_rng(100 * n + s)
    i = np.sort(r.choice(48, n, replace=False)); u = r.permutation(np.unique(g)); v = []
    for t in np.array_split(u, 5):                       # groupes de chats
        k = np.isin(g, t); ref, w = ajuster(X[~k][:, i], y[~k], g[~k], N[:, i]); v.append(auc(y[k], aligner(X[k][:, i], ref).reshape(k.sum(), -1) @ w))
    return n, float(np.mean(v))


if __name__ == "__main__":
    t = time.time()
    with ProcessPoolExecutor(6) as ex:
        R = list(ex.map(un, [(n, s) for n in (6, 12, 18, 24, 30, 36, 42, 48) for s in range(40)], chunksize=8))
    O = {n: [float(np.mean(v)), float(np.std(v) / len(v) ** .5)] for n in sorted({r[0] for r in R}) for v in [[b for a, b in R if a == n]]}
    (RACINE / "results" / "nb_points.json").write_text(json.dumps(O, indent=1)); print({k: np.round(v, 3).tolist() for k, v in O.items()}, f"{time.time()-t:.0f}s")

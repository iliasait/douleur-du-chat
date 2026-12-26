"""Simulation photo -> score : les écarts réels entre détecteur et annotation de Finka (photos Oxford de test)
sont ajoutés aux repères cliniques.   python -m src.bout_en_bout A|A2|R1 corrige|brut"""
import sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .correction import ecarts_test
from .donnees import RACINE
from .evaluation import predire_pli
from .experience import donnees
from .geometrie import aligner, procruste_generalise
from .modeles import MODELES
from .neutres import charger_neutres


def ref_neutre():
    X, m = charger_neutres()
    return procruste_generalise(X[~m.test.to_numpy()])[1]


def _pli(a):
    nom, X, y, g, c, Xb = a
    tr, te = g != c, g == c
    n = Xb.shape[0]
    p, s, z = predire_pli(MODELES[nom], X[tr], y[tr], g[tr], np.concatenate([X[te], *Xb[:, te]]))
    return te, p.reshape(n + 1, -1), s[: te.sum()], z.reshape(n + 1, -1)


if __name__ == "__main__":
    t = time.time(); nom, mode = sys.argv[1:3]
    X, y, g, T = donnees("principal")
    ref = ref_neutre(); A = aligner(X, ref)
    e = ecarts_test(ref)[0 if mode == "corrige" else 1]; r = np.random.default_rng(1)
    Xb = np.stack([A + e[r.integers(len(e), size=len(A))] for _ in range(10)])
    p = np.zeros((11, len(y))); z = p.copy(); s = np.zeros(len(y))
    with ProcessPoolExecutor(int(__import__("os").environ.get("PROC", 4))) as ex:
        for te, a, b, c in ex.map(_pli, [(nom, A, y, g, c, Xb) for c in np.unique(g)]):
            p[:, te], s[te], z[:, te] = a, b, c
    np.savez(RACINE / "results" / f"pred_{nom}_bout_{mode}.npz", y=y, p=p, s=s, z=z, g=g, T=T)
    from sklearn.metrics import roc_auc_score as auc
    d = np.array([q >= s for q in p[1:]])
    print(nom, mode, "manuels", round(auc(y, p[0]), 3), "| photo simulée", np.mean([auc(y, q) for q in p[1:]]).round(3), "sens", d[:, y == 1].mean().round(3), "spé", 1 - d[:, y == 0].mean().round(3), f"{time.time()-t:.0f}s")

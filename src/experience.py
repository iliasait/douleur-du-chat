"""python -m src.experience MODELE TACHE [aleatoire]  -> results/pred_*.npz  (un chat laissé de côté à la fois)"""
import sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.model_selection import StratifiedKFold
from .donnees import RACINE
from .etiquettes import jeu_etiquete
from .modeles import MODELES
from .evaluation import predire_pli

TACHES = {"principal": (1, 3), "T2vT1": (1,), "T2vT3": (3,), "T2vTous": (1, 3, 4)}


def donnees(tache):
    X, m = jeu_etiquete()
    ok = m["T"].isin((2, *TACHES[tache])).to_numpy()
    return X[ok], (m["T"][ok] == 2).to_numpy().astype(int), m.chat[ok].to_numpy(), m["T"][ok].to_numpy()


def _pli(a):
    nom, X, y, g, tr, te, groupes = a
    if set(g[tr]) & set(g[te]) and groupes:
        raise AssertionError("fuite : chat présent des deux côtés")
    return te, *predire_pli(MODELES[nom], X[tr], y[tr], g[tr], X[te])


def lancer(nom, tache, aleatoire=False, processus=4):
    X, y, g, T = donnees(tache)
    if aleatoire:
        plis = list(StratifiedKFold(25, shuffle=True, random_state=0).split(X, y))
    else:
        plis = [(np.flatnonzero(g != c), np.flatnonzero(g == c)) for c in np.unique(g)]
    p, s, z = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    with ProcessPoolExecutor(processus) as ex:
        for te, a, b, c in ex.map(_pli, [(nom, X, y, g, tr, te, not aleatoire) for tr, te in plis]):
            p[te], s[te], z[te] = a, b, c
    suf = "_aleatoire" if aleatoire else ""
    np.savez(RACINE / "results" / f"pred_{nom}_{tache}{suf}.npz", y=y, p=p, s=s, z=z, g=g, T=T)
    return y, p, s, g


if __name__ == "__main__":
    t = time.time()
    from sklearn.metrics import roc_auc_score
    y, p, s, g = lancer(sys.argv[1], sys.argv[2], len(sys.argv) > 3)
    print(sys.argv[1:], "n", len(y), "chats", len(set(g)), "AUC", round(roc_auc_score(y, p), 3), f"{time.time()-t:.0f}s")

"""Finka et al. 2020 (CC BY 4.0) : visages neutres de 19 races, et modèle A2.
python -m src.neutres A2 [bout] | detecteur"""
from __future__ import annotations
import os, re, sys, time, zlib
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from .donnees import RACINE
from .geometrie import aligner, procruste_generalise

XL = RACINE / "data" / "finka2020" / "Data_Sheet_1.xlsx"
CACHE = RACINE / "data" / "finka2020" / "neutres.npz"


def charger_neutres():
    """(X, meta) ; meta.test : moitié réservée au test, tirée par empreinte du nom."""
    if not CACHE.exists():
        f = pd.ExcelFile(XL)
        n = [s for s in f.sheet_names if s.startswith("S7")][0]; q = [s for s in f.sheet_names if s.startswith("S8")][0]
        c = f.parse(n); d = f.parse(q)
        d.columns = [str(k).strip() for k in d.columns]
        ty = d.drop_duplicates("Id").set_index("Id")
        noms = c.iloc[:, 0].astype(str).str.strip()
        np.savez_compressed(CACHE, noms=noms.to_numpy(str), X=c.iloc[:, 1:97].to_numpy(float).reshape(-1, 48, 2),
                            crane=ty["cephalic type"].reindex(noms).astype(str).to_numpy(str), race=ty["breed code"].reindex(noms).astype(str).to_numpy(str))
    z = np.load(CACHE)
    m = pd.DataFrame({k: z[k] for k in ("noms", "crane", "race")})
    m["test"] = [zlib.crc32(n.encode()) % 2 == 0 for n in m.noms]
    return z["X"], m


class A2:
    GRILLE = [(a, l) for a in (0.2, 0.5, 0.8) for l in (0.003, 0.03, 0.3)]
    params = None

    def _fit(self, X, y, g, a, l):
        A, ref = procruste_generalise(X); F = A.reshape(len(A), -1)
        D, W = [], []
        for c in np.unique(g):
            p, q = F[(g == c) & (y == 1)], F[(g == c) & (y == 0)]
            if len(p) and len(q):
                D.append(p.mean(0) - q.mean(0))
            W += [k - k.mean(0) for k in (p, q) if len(k) > 1]
        W = np.concatenate(W); N = aligner(_neutres_app(), ref).reshape(-1, 96)
        S = a * (W.T @ W / len(W)) + (1 - a) * np.cov(N.T)
        w = np.linalg.solve(S + l * np.trace(S) / 96 * np.eye(96), np.mean(D, 0))
        w /= np.sqrt(w @ S @ w)
        return ref, w, -float(F.mean(0) @ w)

    @staticmethod
    def _s(m, X):
        return aligner(X, m[0]).reshape(len(X), -1) @ m[1] + m[2]

    def ajuster(self, X, y, g):
        plis = list(GroupKFold(5).split(X, y, g)); note = {}
        for h in self.GRILLE:
            o = np.zeros(len(y))
            for i, j in plis:
                o[j] = self._s(self._fit(X[i], y[i], g[i], *h), X[j])
            note[h] = roc_auc_score(y, o)
        self.params = max(note, key=note.get); self.m = self._fit(X, y, g, *self.params)
        return self

    def logit(self, X):
        return self._s(self.m, X)


_n = None
def _neutres_app():
    global _n
    if _n is None:
        X, m = charger_neutres(); _n = X[~m.test.to_numpy()]
    return _n


_d = None
def _det(a):
    global _d
    from .vision import Detecteur, lire, nme
    _d = _d or Detecteur()
    f, vrai, race = a; rgb = lire(f)
    if rgb is None:
        return None
    h, w = rgb.shape[:2]
    if vrai[:, 0].max() > w * 1.02 or vrai[:, 1].max() > h * 1.02:      # image d'une autre taille que celle annotée
        return {"nom": f.stem, "race": race, "nme": np.nan, "hors_cadre": True}
    pr = _d.presence(rgb); _, p = _d.complet(rgb, pr)
    return {"nom": f.stem, "race": race, "hors_cadre": False, "vu": pr["chat"] >= .5, "nme": nme(p, vrai) if p is not None else np.inf}


if __name__ == "__main__":
    t = time.time()
    if sys.argv[1] == "detecteur":
        os.environ["FILS"] = "1"
        from concurrent.futures import ProcessPoolExecutor
        X, m = charger_neutres(); I = RACINE / "data" / "oxford_pet" / "images"; r = np.random.default_rng(0); L = []
        for race, i in m.groupby("race").groups.items():
            i = [k for k in i if (I / f"{m.noms[k]}.jpg").exists()]
            L += [(I / f"{m.noms[k]}.jpg", X[k], race) for k in r.permutation(i)[:40]]
        with ProcessPoolExecutor(6) as ex:
            d = pd.DataFrame([x for x in ex.map(_det, L, chunksize=8) if x])
        d.to_csv(RACINE / "results" / "detecteur_races.csv", index=False)
        print(len(d), "hors cadre", d.hors_cadre.sum(), f"{time.time()-t:.0f}s")
        v = d[~d.hors_cadre]; print(v.groupby("race").nme.agg(["size", "median", lambda x: (x > 10).mean()]).round(3))
    else:
        from . import experience
        y, p, s, g = experience.lancer("A2", "principal", processus=6)
        print("A2 AUC", round(roc_auc_score(y, p), 3), f"{time.time()-t:.0f}s")

"""Convention d'annotation : le détecteur a appris CatFLW, le modèle de douleur a appris les repères de Finka.
Sur les photos Oxford annotées par Finka 2020, on apprend le passage de l'une à l'autre (moitié app, moitié test).
python -m src.correction detecter | evaluer"""
import os, sys, time
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from .donnees import RACINE
from .geometrie import aligner, procruste_generalise
from .neutres import charger_neutres

SORTIE = RACINE / "results" / "oxford_deux_annotations.npz"
_c = {}


def _une(a):
    from .vision import Detecteur, lire
    from .modele_final import charger, motif_refus, pas_de_chat
    if not _c:
        _c["d"], _c["m"] = Detecteur(), charger()
    f, k = a; rgb = lire(f)
    if rgb is None:
        return None
    pr = _c["d"].presence(rgb); b, p = _c["d"].complet(rgb, pr)
    return k, p if p is not None else np.full((48, 2), np.nan), "aucun_chat" if pas_de_chat(pr) else motif_refus(p, b, _c["m"]) or ""


def paires():
    """Photos acceptées par les filtres : repères détectés P, repères de Finka V, métadonnées."""
    z = np.load(SORTIE); X, m = charger_neutres()
    ok = z["refus"] == ""
    return z["pred"][ok], X[z["k"][ok]], m.iloc[z["k"][ok]].reset_index(drop=True)


def _biais(A, B):
    d = (B - A).mean(0); return np.zeros((96, 96)), d.ravel()


def _ridge(l):
    def f(A, B):
        r = Ridge(alpha=l).fit(A.reshape(len(A), 96), (B - A).reshape(len(A), 96)); return r.coef_, r.intercept_
    return f


CANDIDATS = {"biais moyen": _biais, **{f"ridge {l}": _ridge(l) for l in (0.03, 0.1, 0.3, 1.0, 3.0)}}
appliquer = lambda A, c: A + (A.reshape(len(A), 96) @ np.asarray(c[0]).T + c[1]).reshape(-1, 48, 2)


def apprendre(ref):
    """Correction dans l'espace de forme, choisie par validation croisée sur la moitié d'apprentissage."""
    P, V, m = paires(); i = ~m.test.to_numpy()
    A, B = aligner(P[i], ref), aligner(V[i], ref); n = {}
    for k, f in CANDIDATS.items():
        n[k] = np.mean([np.linalg.norm(appliquer(A[t], f(A[a], B[a])) - B[t], axis=2).mean() for a, t in KFold(5, shuffle=True, random_state=0).split(A)])
    k = min(n, key=n.get); return CANDIDATS[k](A, B), k, n


def ecarts_test(ref):
    """Écarts détecteur corrigé - annotation Finka, sur la moitié jamais vue."""
    c, k, _ = apprendre(ref); P, V, m = paires(); t = m.test.to_numpy()
    A, B = aligner(P[t], ref), aligner(V[t], ref); return appliquer(A, c) - B, A - B


if __name__ == "__main__":
    t = time.time(); X, m = charger_neutres()
    if sys.argv[1] == "detecter":
        os.environ["FILS"] = "1"
        from concurrent.futures import ProcessPoolExecutor
        I = RACINE / "data" / "oxford_pet" / "images"
        L = [(I / f"{n}.jpg", k) for k, n in enumerate(m.noms) if (I / f"{n}.jpg").exists()]
        with ProcessPoolExecutor(9) as ex:
            r = [x for x in ex.map(_une, L, chunksize=8) if x]
        np.savez_compressed(SORTIE, k=[x[0] for x in r], pred=np.stack([x[1] for x in r]), refus=[x[2] for x in r])
        print(len(r), "photos, refusées", np.mean([x[2] != "" for x in r]).round(3), f"{time.time()-t:.0f}s")
    else:
        ref = procruste_generalise(X[~m.test.to_numpy()])[1]
        c, k, n = apprendre(ref); e, e0 = ecarts_test(ref); io = np.linalg.norm(ref[4] - ref[8])
        f = lambda d: (100 * np.linalg.norm(d, axis=2).mean() / io).round(2)
        print("choisi", k, {a: round(float(b) * 100, 3) for a, b in n.items()}); print("test : erreur % brut", f(e0), "corrigé", f(e), "| biais systématique brut", f(e0.mean(0)[None]), "corrigé", f(e.mean(0)[None]), "n", len(e))

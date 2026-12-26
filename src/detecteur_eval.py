"""Erreur du détecteur sur les 311 images CatFLW hors entraînement (split seed 42 du dépôt d'origine)."""
import json, os, random, sys, time
os.environ["FILS"] = "1"
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np
from .donnees import RACINE
from .vision import Detecteur, lire, nme, pose

D = RACINE / "data" / "catflw" / "CatFLW dataset"


def images_test():
    noms = sorted(D.glob("images/*.png"))
    i = list(range(len(noms))); random.Random(42).shuffle(i)
    return [noms[k] for k in sorted(i[: int(len(noms) * 0.15)])]


_d = None
def _une(f):
    global _d
    _d = _d or Detecteur()
    rgb = lire(f); l = json.loads((D / "labels" / f"{f.stem}.json").read_text())
    vrai = np.array(l["labels"], float)
    pr = _d.presence(rgb)
    b, p = _d.complet(rgb, pr); _, p0 = _d.simple(rgb)
    x1, y1, x2, y2 = [int(max(0, v)) for v in (*vrai.min(0), *vrai.max(0))]
    p_ideal = _d.reperes(rgb, np.array([x1, y1, x2, y2], float) + np.array([-1, -1, 1, 1]) * 0.05 * np.array([x2-x1, y2-y1, x2-x1, y2-y1]))
    gris = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY); face = gris[y1:y2, x1:x2]
    fond = np.ones(gris.shape, bool); fond[y1:y2, x1:x2] = False
    return dict(nom=f.stem, vrai=vrai, pred=p if p is not None else np.full((48, 2), np.nan),
                nme=nme(p, vrai) if p is not None else np.nan, nme_ideal=nme(p_ideal, vrai), nme_simple=nme(p0, vrai) if p0 is not None else np.nan, score_chat=pr["chat"],
                lum_face=face.mean(), lum_fond=gris[fond].mean() if fond.sum() > 100 else np.nan,
                contraste=face.std(), taille=max(x2 - x1, y2 - y1),
                nettete=cv2.Laplacian(cv2.resize(face, (128, 128)), cv2.CV_64F).var())


if __name__ == "__main__":
    t = time.time(); f = images_test()
    with ProcessPoolExecutor(5) as ex:
        r = list(ex.map(_une, f, chunksize=8))
    s = {k: np.array([x[k] for x in r]) for k in r[0]}
    s["roulis"], s["lacet"] = pose(s["vrai"])
    np.savez_compressed(RACINE / "results" / "detecteur_catflw.npz", **s)
    print(len(f), "NME %% chaîne complète : moy %.2f méd %.2f | boîte idéale : moy %.2f" %
          (np.nanmean(s["nme"]), np.nanmedian(s["nme"]), s["nme_ideal"].mean()), "| une passe : moy %.2f échecs %.3f |" % (np.nanmean(s["nme_simple"]), (~(s["nme_simple"] <= 10)).mean()), "chat vu", (s["score_chat"] >= .5).mean().round(3), f"échecs(>10%) {(~(s['nme']<=10)).mean():.3f} {time.time()-t:.0f}s")

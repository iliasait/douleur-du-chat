"""python -m src.robustesse races | perturbations"""
import os, re, sys, time
os.environ["FILS"] = "1"
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np, pandas as pd
from .donnees import RACINE
from .vision import Detecteur, lire, pose
from .modele_final import analyser, charger

PET = RACINE / "data" / "oxford_pet"
_c = {}
def _outils():
    if not _c:
        _c["d"], _c["m"] = Detecteur(), charger()
    return _c["d"], _c["m"]


def _resume(r):
    return {"refus": r["refus"] or "", "p": r.get("p", np.nan)}


def _photo(a):
    f, race, espece = a
    d, m = _outils(); rgb = lire(f)
    if rgb is None:
        return None
    r = analyser(rgb, d, m); o = {"fichier": f.name, "race": race, "espece": espece, **_resume(r)}
    if r.get("reperes") is not None:
        x1, y1, x2, y2 = [int(max(0, v)) for v in r["boite"]]
        c = rgb[y1:y2, x1:x2]
        o["lum_face"] = float(cv2.cvtColor(c, cv2.COLOR_RGB2GRAY).mean()) if c.size else np.nan
        o["roulis"], o["lacet"] = [float(v[0]) for v in pose(r["reperes"][None])]
    return o


def races(par_race=60, par_chien=8):
    r = np.random.default_rng(0); L = {}
    for l in (PET / "annotations" / "list.txt").read_text().splitlines():
        if not l.startswith("#"):
            n, _, e, _ = l.split(); L.setdefault((re.sub(r"_\d+$", "", n), "chat" if e == "1" else "chien"), []).append(n)
    return [(PET / "images" / f"{n}.jpg", k, e) for (k, e), v in L.items()
            for n in r.permutation(sorted(v))[: par_race if e == "chat" else par_chien]]


def _gamma(x, g): return (255 * (x / 255.0) ** g).astype(np.uint8)
def _rot(x, a):
    h, w = x.shape[:2]; M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1)
    return cv2.warpAffine(x, M, (w, h), borderMode=cv2.BORDER_REFLECT)
def _persp(x, k):
    """Rotation latérale simulée : un côté de l'image rétréci de k."""
    h, w = x.shape[:2]; s = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    t = np.float32([[0, 0], [w * (1 - k / 2), h * k / 2], [w * (1 - k / 2), h * (1 - k / 2)], [0, h]])
    return cv2.warpPerspective(x, cv2.getPerspectiveTransform(s, t), (w, h), borderMode=cv2.BORDER_REFLECT)
def _ombre(x):
    r = np.linspace(0.25, 1.0, x.shape[1])[None, :, None]
    return (x * r).astype(np.uint8)
def _bruit(x, s): return np.clip(x + np.random.default_rng(0).normal(0, s, x.shape), 0, 255).astype(np.uint8)

PERTURBATIONS = {
    "sombre (gamma 2)": lambda x: _gamma(x, 2.0), "très sombre (gamma 3,5)": lambda x: _gamma(x, 3.5),
    "surexposé (gamma 0,4)": lambda x: _gamma(x, 0.4), "ombre latérale": _ombre,
    "rotation 15°": lambda x: _rot(x, 15), "rotation 30°": lambda x: _rot(x, 30),
    "perspective 25 %": lambda x: _persp(x, 0.25), "perspective 45 %": lambda x: _persp(x, 0.45),
    "flou": lambda x: cv2.GaussianBlur(x, (0, 0), max(x.shape) / 200), "bruit": lambda x: _bruit(x, 25),
    "JPEG 15": lambda x: cv2.cvtColor(cv2.imdecode(cv2.imencode(".jpg", x[..., ::-1], [1, 15])[1], 1), cv2.COLOR_BGR2RGB),
}


def _pert(f):
    d, m = _outils(); rgb = lire(f); r0 = analyser(rgb, d, m)
    o = [{"fichier": f.stem, "perturbation": "aucune", **_resume(r0)}]
    if r0["refus"] is None:
        o += [{"fichier": f.stem, "perturbation": k, **_resume(analyser(np.ascontiguousarray(h(rgb)), d, m))} for k, h in PERTURBATIONS.items()]
    return o


if __name__ == "__main__":
    t = time.time()
    with ProcessPoolExecutor(int(os.environ.get("PROC", "5"))) as ex:
        if sys.argv[1] == "races":
            r = [x for x in ex.map(_photo, races(), chunksize=8) if x]
        else:
            from .detecteur_eval import images_test
            r = [y for x in ex.map(_pert, images_test()[::4], chunksize=2) for y in x]
    d = pd.DataFrame(r); d.to_csv(RACINE / "results" / f"robustesse_{sys.argv[1]}.csv", index=False)
    print(len(d), f"{time.time()-t:.0f}s"); print(d.refus.value_counts().to_dict())

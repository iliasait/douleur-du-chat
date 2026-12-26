"""Interface locale : python -m uvicorn web.app:app --port 8765
Les photos sont traitées en mémoire, jamais enregistrées ni envoyées ailleurs."""
import hashlib, io, json, os
from contextlib import asynccontextmanager
from pathlib import Path
import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
os.environ.setdefault("FILS", str(min(8, os.cpu_count() or 4)))
from src.modele_final import AVERTISSEMENT, analyser, cadrage, charger, combiner, signes
from src.vision import Detecteur

ICI = Path(__file__).parent
TAILLE_MAX, PIXELS_MAX, PHOTOS_MAX = 15 * 2**20, 60_000_000, 5
E = {}


@asynccontextmanager
async def demarrage(_):
    E["det"], E["m"] = Detecteur(), charger()
    E["ref"] = json.loads((ICI.parent / "models" / "reference.json").read_text(encoding="utf-8"))
    yield


app = FastAPI(title="Repérage de la douleur féline (prototype)", lifespan=demarrage)


def decoder(octets):
    try:
        w, h = Image.open(io.BytesIO(octets)).size      # lit l'en-tête seulement
    except Exception:
        raise HTTPException(415, "Format non lu. Utilisez une image JPEG, PNG ou WebP.")
    if w * h > PIXELS_MAX:
        raise HTTPException(413, "Image trop grande (60 mégapixels au maximum).")
    im = cv2.imdecode(np.frombuffer(octets, np.uint8), cv2.IMREAD_COLOR)     # applique l'orientation EXIF
    if im is None:
        raise HTTPException(415, "Format non lu. Utilisez une image JPEG, PNG ou WebP.")
    k = 1600 / max(im.shape[:2])
    if k < 1:
        im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


@app.get("/")
def page():
    return FileResponse(ICI / "index.html")


MODELES = {"visage": "cat_face_localizer.tflite", "reperes": "cat_face_landmarks_full.tflite"}


@app.get("/litert/wasm/{nom}.wasm")
def wasm(nom: str):
    """Version compressée d'avance : trois fois moins à télécharger pour le téléphone."""
    f = ICI / "litert" / "wasm" / f"{nom}.wasm.gz"
    if f.parent != ICI / "litert" / "wasm" or not f.is_file():
        raise HTTPException(404)
    return FileResponse(f, media_type="application/wasm", headers={"Content-Encoding": "gzip", "Cache-Control": "max-age=604800"})


app.mount("/polices", StaticFiles(directory=ICI / "polices"))      # Gabarito (OFL), servie en local
app.mount("/litert", StaticFiles(directory=ICI / "litert"))        # LiteRT.js 2.6.0 (Google, Apache 2.0) : suivi dans le navigateur


@app.get("/modeles/{nom}")
def modele(nom: str):
    if nom not in MODELES:
        raise HTTPException(404)
    return FileResponse(ICI.parent / "models" / "hf_landmarks" / MODELES[nom], headers={"Cache-Control": "max-age=604800"})


@app.get("/api/infos")
def infos():
    return {"reference": {k: v for k, v in E["ref"].items() if k not in ("quantiles", "signes")}, "avertissement": AVERTISSEMENT}


@app.post("/api/analyser")
def api(photos: list[UploadFile] = File(...), forcer: bool = Form(False), race: str = Form("")):
    """1 à 5 photos différentes du même chat, prises à la suite. race : code de /api/infos, vide si inconnue. Les photos refusées ou en double ne comptent pas."""
    if len(photos) > PHOTOS_MAX:
        raise HTTPException(413, "5 photos au maximum.")
    if race and race not in E["ref"]["races"]:
        raise HTTPException(422, "Race inconnue.")
    dec = E["ref"]["races"][race]["decalage"] if race else 0.0
    detail, bons, vues = [], [], set()
    for photo in photos:
        octets = photo.file.read(TAILLE_MAX + 1)
        if len(octets) > TAILLE_MAX:
            raise HTTPException(413, "Fichier trop lourd (15 Mo au maximum).")
        e = hashlib.sha256(octets).digest()
        if e in vues:
            detail.append({"refus": "doublon", "plusieurs_chats": False}); continue
        vues.add(e); rgb = decoder(octets); h, w = rgb.shape[:2]
        r = analyser(rgb, E["det"], E["m"], forcer=forcer)
        d = {"refus": r["refus"], "plusieurs_chats": r["presence"]["nb_chats"] > 1}
        if r.get("reperes") is not None:
            d["reperes"] = (r["reperes"] / [w, h]).round(4).tolist()
        if r["refus"] is None:
            bons.append(r)
        detail.append(d)
    out = {"photos": detail, "utilisees": len(bons), "avertissement": AVERTISSEMENT}
    if bons:
        c = combiner([r["z"] - dec for r in bons], E["m"]); q = np.array(E["ref"]["quantiles"])
        rang = int(np.clip(np.searchsorted(q, c["p_une"]), 0, 100))
        niveau = {"incertain": "incertain", "rien": "faible", "douleur": "fort" if rang >= 90 else "possible"}[c["reponse"]]
        out |= {"indice": round(100 * c["p"], 1), "bas": round(100 * c["bas"], 1), "haut": round(100 * c["haut"], 1), "rang": rang, "niveau": niveau,
                "signes": [{"nom": k, "rang": int(np.clip(np.searchsorted(E["ref"]["signes"][k], v.mean()), 0, 100))}
                           for k, v in signes(np.stack([r["reperes"] for r in bons]), E["m"]).items()],
                "regions": {k: round(float(np.mean([r["contributions"][k] for r in bons])), 3) for k in bons[0]["contributions"]}}
    return out


@app.post("/api/cadrer")
def cadrer(image: UploadFile = File(...), suivi: bool = Form(False), echelle: float = Form(1.0)):
    """Une image du scan : repères et conseil de cadrage, sans aucun score."""
    octets = image.file.read(2 * 2**20 + 1)
    if len(octets) > 2 * 2**20:
        raise HTTPException(413, "Image de scan trop lourde.")
    rgb = decoder(octets); h, w = rgb.shape[:2]; o = cadrage(rgb, E["det"], E["m"], suivi, echelle)
    if o.get("reperes") is not None:
        o["reperes"] = (o["reperes"] / [w, h]).round(4).tolist()
    return o

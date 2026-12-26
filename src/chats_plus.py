"""Photos de chats ouvertes, sans étiquette de douleur : Open Images V7 et COCO 2017 (sources officielles).
python -m src.chats_plus liste | images | reperes"""
import csv, io, json, os, sys, time, urllib.request as u, zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np
from .donnees import RACINE

D = RACINE / "data" / "chats_plus"
OI = {"validation": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
      "test": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
      "train": "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv"}
CHAT, COTE_MIN = "/m/01yrx", 0.35
COCO = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
SANS_ND = {1, 2, 4, 5, 7, 8}                 # licences COCO sans clause « pas de modification »


def _oi(part):
    """Lecture au fil de l'eau : photo réelle, un seul animal par boîte, boîte d'au moins 35 % du grand côté."""
    r = {}
    with u.urlopen(OI[part], timeout=60) as f:
        for l in io.TextIOWrapper(f, encoding="utf-8"):
            if f",{CHAT}," not in l:
                continue
            c = l.rstrip("\n").split(",")                 # ImageID,Source,Label,Conf,XMin,XMax,YMin,YMax,Occ,Trunc,Group,Depict,Inside
            a = max(float(c[5]) - float(c[4]), float(c[7]) - float(c[6]))
            if a >= COTE_MIN and c[10] != "1" and c[11] != "1" and c[12] != "1":
                r[c[0]] = f"https://open-images-dataset.s3.amazonaws.com/{part}/{c[0]}.jpg"
    return [("oi_" + k, v) for k, v in sorted(r.items())]


def _coco():
    z = zipfile.ZipFile(io.BytesIO(u.urlopen(COCO, timeout=110).read())); L = []
    for p in ("train2017", "val2017"):
        j = json.loads(z.read(f"annotations/instances_{p}.json")); im = {i["id"]: i for i in j["images"]}; ok = set()
        for a in j["annotations"]:
            if a["category_id"] == 17 and not a["iscrowd"]:
                i = im[a["image_id"]]
                if i["license"] in SANS_ND and max(a["bbox"][2:]) >= COTE_MIN * max(i["width"], i["height"]):
                    ok.add(a["image_id"])
        L += [(f"coco_{k}", f"http://images.cocodataset.org/{p}/{k:012d}.jpg") for k in sorted(ok)]
    return L


def _tirer(a):
    f = D / "images" / f"{a[0]}.jpg"
    if f.exists():
        return 1
    for _ in range(3):
        try:
            b = u.urlopen(a[1], timeout=30).read()
            if b[:2] == b"\xff\xd8":
                t = f.with_suffix(".tmp"); t.write_bytes(b); t.replace(f); return 1
        except Exception:
            time.sleep(1)
    return 0


O = RACINE / "data" / "oxford_pet" / "images"


def oxford():
    """Chats Oxford, sans la moitié test de Finka 2020."""
    from .neutres import charger_neutres
    m = charger_neutres()[1]; non = set(m.noms[m.test])
    return [f"ox_{f.stem}" for f in sorted(O.glob("*.jpg")) if f.stem[0].isupper() and f.stem not in non]


_c = {}
def _une(nom):
    """Repères filtrés comme dans l'outil, et visage redressé en 224 x 224."""
    import cv2
    from .modele_final import charger, motif_refus, pas_de_chat
    from .vision import Detecteur, lire
    if not _c:
        cv2.setNumThreads(1); _c["d"], _c["m"] = Detecteur(), charger()
    rgb = lire(O / f"{nom[3:]}.jpg" if nom.startswith("ox_") else D / "images" / f"{nom}.jpg")
    if rgb is None:
        return None
    k = 1024 / max(rgb.shape[:2])
    if k < 1:
        rgb = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    pr = _c["d"].presence(rgb)
    if pas_de_chat(pr):
        return nom, None, None, "aucun_chat"
    b, p = _c["d"].complet(rgb, pr); m = motif_refus(p, b, _c["m"])
    return (nom, p, visage(rgb, p), "") if m is None else (nom, None, None, m)


def visage(rgb, p, n=224):
    """Visage redressé, yeux horizontaux, cadré sur les repères avec une marge."""
    import cv2
    d, g = p[[4, 5]].mean(0), p[[8, 9]].mean(0); v = g - d; a = np.degrees(np.arctan2(v[1], v[0]))
    c = (p.min(0) + p.max(0)) / 2; R = cv2.getRotationMatrix2D(tuple(map(float, c)), a, 1.0)
    q = p @ R[:, :2].T + R[:, 2]; lo, hi = q.min(0), q.max(0); s = n / (1.35 * (hi - lo).max())
    R = R * s; R[:, 2] += n / 2 - s * (lo + hi) / 2
    return cv2.warpAffine(rgb, R, (n, n), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


if __name__ == "__main__":
    t = time.time(); (D / "images").mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "liste":
        with ThreadPoolExecutor(4) as ex:
            F = [ex.submit(_oi, p) for p in OI] + [ex.submit(_coco)]; L = [x for f in F for x in f.result()]
        (D / "liste.json").write_text(json.dumps(L)); print(len(L), "photos", {s: sum(n.startswith(s) for n, _ in L) for s in ("oi", "coco")}, f"{time.time()-t:.0f}s")
    elif sys.argv[1] == "images":
        L = json.loads((D / "liste.json").read_text()); T = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
        with ThreadPoolExecutor(32) as ex:
            r = list(ex.map(lambda a: _tirer(a) if time.time() - t < T else None, L))
        print("présentes", sum(x == 1 for x in r), "échecs", r.count(0), "restantes", r.count(None), f"{time.time()-t:.0f}s")
    else:                                       # par lots, relançable : ne traite que les nouvelles photos
        os.environ["FILS"] = "1"; from collections import Counter
        P = D / "lots"; P.mkdir(exist_ok=True); faits = {n for f in P.glob("*.npz") for n in np.load(f)["vus"].tolist()}
        noms = [n for n in oxford() + sorted(f.stem for f in (D / "images").glob("*.jpg")) if n not in faits]
        c = Counter()
        with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 9) as ex:
            for i in range(0, len(noms), 1500):
                lot = noms[i:i + 1500]; r = [x for x in ex.map(_une, lot, chunksize=16) if x]; ok = [x for x in r if not x[3]]
                c.update(x[3] or "retenue" for x in r)
                np.savez(P / f"{int(time.time()*1000)}.npz", vus=np.array(lot), noms=np.array([x[0] for x in ok], str),
                         X=np.stack([x[1] for x in ok]), visages=np.stack([x[2] for x in ok]))
                print(i + len(lot), "/", len(noms), dict(c), f"{time.time()-t:.0f}s", flush=True)
        L = [np.load(f) for f in sorted(P.glob("*.npz"))]
        np.savez(D / "reperes.npz", **{k: np.concatenate([z[k] for z in L]) for k in ("noms", "X", "visages")})
        print("total retenues", sum(len(z["noms"]) for z in L), f"{time.time()-t:.0f}s")

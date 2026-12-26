"""Photo -> chat présent ? -> visage -> 48 repères.
Détecteurs réutilisés : SSDLite COCO (torchvision) pour la présence d'un chat,
hugocornellier/cat-face-landmarks (CC BY-NC 4.0) pour le visage et les repères."""
from __future__ import annotations
import os
import threading
import cv2
import numpy as np
from .donnees import RACINE

DOSSIER = RACINE / "models" / "hf_landmarks"
CHAT_COCO, CHIEN_COCO = 17, 18


def _interp(nom):
    from ai_edge_litert.interpreter import Interpreter
    i = Interpreter(str(DOSSIER / nom), num_threads=int(os.environ.get("FILS", "4")))
    i.allocate_tensors()
    return i


class Detecteur:
    def __init__(self, avec_filtre=True):
        self.loc, self.rep = _interp("cat_face_localizer.tflite"), _interp("cat_face_landmarks_full.tflite")
        self.verrou = threading.Lock()
        self.filtre = None
        if avec_filtre:
            import torch
            from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights as W
            torch.set_num_threads(int(os.environ.get("FILS", "4")))
            self.filtre = ssdlite320_mobilenet_v3_large(weights=W.COCO_V1).eval()

    @staticmethod
    def _run(it, x):
        it.set_tensor(it.get_input_details()[0]["index"], x[None].astype(np.float32))
        it.invoke()
        return it.get_tensor(it.get_output_details()[0]["index"])[0]

    def presence(self, rgb):
        """Scores chat/chien du détecteur COCO, boîte du chat principal, nombre de chats."""
        import torch
        with torch.no_grad():
            o = self.filtre([torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255])[0]
        s = lambda k: float(max(o["scores"][o["labels"] == k].tolist(), default=0.0))
        i = (o["labels"] == CHAT_COCO).nonzero()[:, 0]
        boite = o["boxes"][i[0]].numpy() if len(i) else None      # boîtes triées par score
        autres = int((o["scores"][i] >= 0.5).sum())
        return {"chat": s(CHAT_COCO), "chien": s(CHIEN_COCO), "boite": boite, "nb_chats": autres}

    def visage(self, rgb):
        h, w = rgb.shape[:2]
        e = 224 / max(h, w); nh, nw = max(1, round(h * e)), max(1, round(w * e))
        dy, dx = (224 - nh) // 2, (224 - nw) // 2
        t = np.zeros((224, 224, 3), np.float32)
        t[dy:dy + nh, dx:dx + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if e < 1 else cv2.INTER_LINEAR) / 255
        with self.verrou:
            b = self._run(self.loc, t) * 224
        x1, y1, x2, y2 = (b[0] - dx) / e, (b[1] - dy) / e, (b[2] - dx) / e, (b[3] - dy) / e
        return np.array([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)])

    def reperes(self, rgb, boite, marge=0.1):
        h, w = rgb.shape[:2]
        x1, y1, x2, y2 = boite
        mx, my = (x2 - x1) * marge, (y2 - y1) * marge
        x1, y1 = int(max(0, np.floor(x1 - mx))), int(max(0, np.floor(y1 - my)))
        x2, y2 = int(min(w, np.ceil(x2 + mx))), int(min(h, np.ceil(y2 + my)))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        c = cv2.resize(rgb[y1:y2, x1:x2], (384, 384), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
        with self.verrou:
            p = self._run(self.rep, c).reshape(48, 2)
        return p * [x2 - x1, y2 - y1] + [x1, y1]

    def _visage_dans(self, rgb, boite, marge):
        """Relance le localisateur sur un recadrage carré : meilleure résolution utile."""
        h, w = rgb.shape[:2]
        cx, cy = (boite[0] + boite[2]) / 2, (boite[1] + boite[3]) / 2
        c = max(boite[2] - boite[0], boite[3] - boite[1]) * (1 + marge) / 2
        x1, y1, x2, y2 = int(max(0, cx - c)), int(max(0, cy - c)), int(min(w, cx + c)), int(min(h, cy + c))
        if x2 - x1 < 16 or y2 - y1 < 16:
            return boite
        return self.visage(rgb[y1:y2, x1:x2]) + [x1, y1, x1, y1]

    def complet(self, rgb, presence=None):
        """Trois étages : chat (COCO) -> visage dans la boîte du chat -> visage affiné -> repères."""
        if presence and presence["boite"] is not None and presence["chat"] >= 0.5:
            b = self._visage_dans(rgb, presence["boite"], 0.1)
        else:
            b = self.visage(rgb)
        b = self._visage_dans(rgb, b, 1.0)
        return b, self.reperes(rgb, b)

    def simple(self, rgb):
        """Usage d'origine du modèle : une seule passe sur l'image entière (référence)."""
        b = self.visage(rgb)
        return b, self.reperes(rgb, b)


def nme(pred, vrai):
    """Erreur moyenne normalisée par la distance entre coins externes des yeux (en %)."""
    a, b = vrai[4], vrai[8]
    return 100 * np.linalg.norm(pred - vrai, axis=1).mean() / np.linalg.norm(a - b)


def pose(X):
    """Indicateurs d'angle : roulis (degrés) et dissymétrie nez-yeux (0 = face)."""
    X = np.asarray(X, float)
    d, g, nez = X[:, [4, 5]].mean(1), X[:, [8, 9]].mean(1), X[:, 16]
    v = g - d
    roulis = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    t = ((nez - d) * v).sum(1) / (v ** 2).sum(1)
    return roulis, 2 * t - 1


def lire(chemin):
    im = cv2.imdecode(np.fromfile(str(chemin), np.uint8), cv2.IMREAD_COLOR)
    return None if im is None else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

"""Vidéo d'essai : une vraie photo de chat qui bouge, tourne et s'approche, avec la position exacte des repères.  python -m tests.navigateur.video_essai DOSSIER -> chat.mjpeg, verite.json"""
import sys, json, cv2, numpy as np
from src.neutres import charger_neutres
X, m = charger_neutres(); P = X[(m.noms == "Abyssinian_141").to_numpy()][0]; im = cv2.imread("data/oxford_pet/images/Abyssinian_141.jpg")
W, H, N, s = 960, 1280, 240, sys.argv[1]; V = []; f = open(s + "/chat.mjpeg", "wb"); c = P.mean(0)
for i in range(N):
    t = 2 * np.pi * i / N; a = np.radians(12 * np.sin(2 * t)); k = 1.75 + .25 * np.sin(t); q = [W / 2 + 170 * np.sin(2 * t), H * .45 + 110 * np.sin(3 * t)]
    R = k * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); M = np.c_[R, q - R @ c]
    o = cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101); f.write(cv2.imencode(".jpg", o, [1, 92])[1].tobytes()); V.append((P @ R.T + M[:, 2]).round(1).tolist())
f.close(); json.dump(V, open(s + "/verite.json", "w")); print("ok")

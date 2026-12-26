"""Addendum 6, M2-image (exploratoire) : l'élève regarde la photo, d'après le tri fait par le modèle à repères.
python -m src.auto_image traits K N | juger"""
import json, sys, time
import numpy as np
from .auto import PART
from .chats_plus import D, visage
from .donnees import RACINE

MOY, ET = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)


def traits(V, fils=3):
    """DINOv2-small (Meta, Apache 2.0) gelé : jeton global et moyenne des zones."""
    import torch
    from transformers import Dinov2Model
    torch.set_num_threads(fils); m = Dinov2Model.from_pretrained(RACINE / "models" / "dinov2", use_safetensors=True).eval(); S = []
    with torch.no_grad():
        for i in range(0, len(V), 32):
            x = torch.from_numpy((V[i:i + 32].astype(np.float32) / 255 - MOY) / ET).permute(0, 3, 1, 2)
            h = m(x).last_hidden_state; S.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).numpy())
    return np.concatenate(S)


def juger():
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score as auc
    from .modele_final import charger, lineaire
    from .test_externe import PHOTOS, D as FGS
    from .vision import Detecteur, lire
    z = np.load(D / "reperes.npz"); m = charger(); F = np.concatenate([np.load(f) for f in sorted(D.glob("traits_*.npy"), key=lambda f: int(f.stem.split("_")[1]))])
    note = lineaire(z["X"], m); assert len(F) == len(note)
    r = np.random.default_rng(0); test = r.random(len(F)) < .2                     # contrôle : l'élève imite-t-il le tri sur des photos non vues ?
    b, h = np.quantile(note[~test], [PART, 1 - PART]); i = ~test & ((note <= b) | (note >= h)); mu, sd = F[~test].mean(0), F[~test].std(0)
    c = LogisticRegression(alpha=100.0, max_iter=3000).fit((F[i] - mu) / sd, note[i] >= h); e = lambda T: c.decision_function((T - mu) / sd)
    det = Detecteur(); V, X = [], []
    for k in PHOTOS:
        rgb = lire(FGS / "photos" / f"{k}.png"); p = det.complet(rgb, det.presence(rgb))[1]; V.append(visage(rgb, p)); X.append(p)
    n = np.array([v[0] for v in PHOTOS.values()]); a2, im = lineaire(np.stack(X), m), e(traits(np.stack(V)))
    s = lambda v: {"spearman": float(spearmanr(n, v)[0]), "p_unilateral": float(np.mean([spearmanr(r.permutation(n), v)[0] >= spearmanr(n, v)[0] for _ in range(3000)])),
                   "auc_2_contre_0": float(auc(n[n != 1] == 2, v[n != 1]))}
    k = test & ((note <= b) | (note >= h)); std = lambda v, ref: (v - ref.mean()) / ref.std()
    O = {"n_tri": int(i.sum()), "imitation_auc_photos_non_vues": float(auc(note[k] >= h, e(F[k]))), "correlation_photos_non_vues": float(np.corrcoef(note[test], e(F[test]))[0, 1]),
         "A2": s(a2), "image": s(im), "moyenne": s(std(a2, note[test]) + std(im, e(F[test]))),
         "photos": {k: [int(v[0]), round(float(a), 2), round(float(q), 2)] for (k, v), a, q in zip(PHOTOS.items(), a2, im)}}
    (RACINE / "results" / "auto_image.json").write_text(json.dumps(O, indent=1), encoding="utf-8"); print(json.dumps(O, indent=0))


if __name__ == "__main__":
    t = time.time()
    if sys.argv[1] == "traits":
        k, n = int(sys.argv[2]), int(sys.argv[3]); V = np.array_split(np.load(D / "reperes.npz")["visages"], n)[k]
        np.save(D / f"traits_{k}.npy", traits(V)); print(k, len(V), f"{time.time()-t:.0f}s")
    else:
        juger()

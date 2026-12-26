"""python -m src.test_externe : 12 chats du manuel FGS (Evangelista 2019, CC BY 4.0) dans la chaîne déployée."""
import json
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score as auc
from .donnees import RACINE

# une photo par chat ; niveau = note illustrée par les auteurs (une seule unité d'action par photo)
PHOTOS = {"p2_0": (0, "oreilles"), "p2_1": (1, "oreilles"), "p2_2": (2, "oreilles"), "p2_11": (1, "yeux"),
          "p3_4": (0, "museau"), "p3_2": (1, "museau"), "p3_1": (2, "museau"), "p3_7": (0, "moustaches"),
          "p4_8": (0, "tête"), "p4_10": (2, "tête"), "p4_2": (1, "tête"), "p4_11": (2, "tête")}

D = RACINE / "data" / "fgs_manuel"


def extraire():
    """Photos du manuel, rendues depuis le PDF officiel."""
    import pypdfium2 as P, pypdfium2.raw as R
    (D / "photos").mkdir(exist_ok=True); d = P.PdfDocument(D / "manuel.pdf")
    for i in range(1, 4):
        g = d[i]
        for n, o in enumerate(o for o in g.get_objects() if o.type == R.FPDF_PAGEOBJ_IMAGE):
            if f"p{i+1}_{n}" in PHOTOS:
                l, b, r, t = o.get_bounds()
                g.render(scale=4, crop=(l, b, g.get_width() - r, g.get_height() - t)).to_pil().convert("RGB").save(D / "photos" / f"p{i+1}_{n}.png")


if __name__ == "__main__":
    extraire()
    from .modele_final import analyser, charger
    from .vision import Detecteur, lire
    det, m = Detecteur(), charger(); L = []
    for k, (n, u) in PHOTOS.items():
        r = analyser(lire(D / "photos" / f"{k}.png"), det, m)
        L.append({"photo": k, "niveau": n, "unite": u, "refus": r["refus"], "p": r.get("p")}); print(L[-1])
    v = [x for x in L if x["p"] is not None]; n = np.array([x["niveau"] for x in v]); p = np.array([x["p"] for x in v])
    rho = spearmanr(n, p)[0]; r = np.random.default_rng(0)
    pv = np.mean([spearmanr(r.permutation(n), p)[0] >= rho for _ in range(5000)]); e = n != 1
    O = {"photos": L, "analysees": len(v), "spearman": float(rho), "p_permutation_unilateral": float(pv),
         "auc_2_contre_0": float(auc(n[e] == 2, p[e])), "n_2": int((n == 2).sum()), "n_0": int((n == 0).sum())}
    (RACINE / "results" / "test_externe.json").write_text(json.dumps(O, indent=1, ensure_ascii=False), encoding="utf-8")
    print({k: v for k, v in O.items() if k != "photos"}, "seuil", m["seuil"])

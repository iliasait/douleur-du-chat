"""python -m src.signes : les signes affichés changent-ils vraiment avec la douleur ? -> results/signes.json"""
import json
import numpy as np
from .donnees import RACINE
from .experience import donnees
from .modele_final import charger, signes

if __name__ == "__main__":
    X, y, g, _ = donnees("principal"); m = charger(); B = np.random.default_rng(0).integers(25, size=(3000, 25)); O = {}
    for n, v in signes(X, m, False).items():
        d = np.array([v[(g == c) & (y == 1)].mean() - v[(g == c) & (y == 0)].mean() for c in np.unique(g)]) / v.std()
        O[n] = {"ecart_en_ecarts_types": [float(d.mean()), *np.percentile(d[B].mean(1), [2.5, 97.5]).tolist()], "chats_concernes": float((d > 0).mean())}; print(n, O[n])
    (RACINE / "results" / "signes.json").write_text(json.dumps(O, indent=1), encoding="utf-8")

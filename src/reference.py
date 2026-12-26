"""Fiabilité affichée par l'interface, pour 1 à 5 photos avec droit de répondre « je ne sais pas » (addendum 11), et indice des
photos ordinaires (Oxford-IIIT Pet).   python -m src.reference -> models/reference.json, results/reponses.json"""
import json
import numpy as np, pandas as pd
from .donnees import RACINE
from .modele_final import PART_MARGE, charger, combiner, signes
from .races import deployer


def fiabilite(S, s, d, B):
    """S (chat, tirage, séance), la première séance étant la douloureuse ; seuil s et marge d de chaque pli."""
    y = np.array([1, 0, 0]); s, d = s[:, None, None], d[:, None, None]; r = np.abs(S - s) >= d; h = S >= s
    bon = [((h == y) & r)[:, :, k].sum((1, 2)) for k in (slice(0, 1), slice(1, 3))]; rep = [r[:, :, k].sum((1, 2)) for k in (slice(0, 1), slice(1, 3))]
    se, sp = (lambda i, q=q: bon[q][i].sum(-1) / rep[q][i].sum(-1) for q in (0, 1)); tout = np.arange(len(S))
    ic = lambda f: [float(f(tout)), *np.percentile(f(B), [2.5, 97.5]).tolist()]
    vp, fp = float((h & r)[:, :, 0].mean()), float((h & r)[:, :, 1:].mean())           # signalements parmi tous les cas
    return {"sensibilite": ic(se), "specificite": ic(sp), "exactitude_equilibree": ic(lambda i: (se(i) + sp(i)) / 2), "couverture": float(r.mean()),
            "sans_reponse_douleur": float(1 - r[:, :, 0].mean()), "douleur_manquee": float((~h & r)[:, :, 0].mean()), "vpp": {str(int(100 * q)): q * vp / (q * vp + (1 - q) * fp) for q in (.01, .05, .20)}}


if __name__ == "__main__":
    d = pd.read_csv(RACINE / "results" / "robustesse_races.csv", keep_default_na=False); m = charger(); a, b = m["platt"]
    p = pd.to_numeric(d[d.espece == "chat"].p, errors="coerce").dropna().to_numpy(); rep = [combiner([z], m)["reponse"] for z in (np.log(p / (1 - p)) - b) / a]
    h = np.load(RACINE / "results" / "hypotheses_scores.npz"); B = np.random.default_rng(0).integers(25, size=(3000, 25))
    o = {"n": len(p), "quantiles": np.quantile(p, np.linspace(0, 1, 101)).round(5).tolist(), "ordinaires_une_photo": {k: rep.count(k) / len(rep) for k in ("douleur", "incertain", "rien")},
         "usages": {str(i + 1): fiabilite(h["S"][:, i], h["s"][:, i], PART_MARGE * h["marge"][:, i], B) for i in range(5)}}
    N = signes(np.load(RACINE / "data" / "chats_plus" / "reperes.npz")["X"], m)          # 7 984 photos de chats ordinaires
    o["signes"] = {k: np.quantile(v, np.linspace(0, 1, 101)).round(4).tolist() for k, v in N.items()}
    o["races"] = deployer(m)                                                          # addendum 13
    (RACINE / "models" / "reference.json").write_text(json.dumps(o), encoding="utf-8")
    (RACINE / "results" / "reponses.json").write_text(json.dumps({k: v for k, v in o.items() if k not in ("quantiles", "signes")}, indent=1), encoding="utf-8")
    print(o["ordinaires_une_photo"])
    for k, v in o["usages"].items(): print(k, {c: np.round(list(x.values()) if isinstance(x, dict) else x, 3).tolist() for c, x in v.items()})

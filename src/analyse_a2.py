"""python -m src.analyse_a2 : addendum (A2, visages neutres, détecteur par race) -> results/metriques_a2.json"""
import json, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as auc
from . import analyse as an
from .evaluation import platt_et_seuil, sig, tirages
from .experience import donnees
from .modeles import MODELES
from .neutres import charger_neutres

ic = an.ic


def fausses_alertes(nom):
    """Modèle ajusté sur les 25 chats, seuil appris hors pli, appliqué aux visages neutres réservés au test."""
    d = an.lire(f"{nom}_principal"); a, b, s = platt_et_seuil(d["z"], d["y"])
    X, y, g, _ = donnees("principal"); m = MODELES[nom]().ajuster(X, y, g)
    N, t = charger_neutres(); N, t = N[t.test], t[t.test].reset_index(drop=True)
    p = sig(a * m.logit(N) + b); al = p >= s; r = np.random.default_rng(0)
    f = lambda v: {"n": len(v), "taux": [float(v.mean()), *ic([r.choice(v, len(v)).mean() for _ in range(2000)])]}
    o = {"ensemble": f(al), "clinique_non_douleur_hors_pli": float((sig(a * d["z"] + b) >= s)[d["y"] == 0].mean()),
         "crane": {k: f(al[t.crane == k]) for k in ("Dol", "Mes", "Bra")}, "race": {k: f(al[(t.race == k).to_numpy()]) for k in sorted(t.race.unique())}}
    # sensibilité clinique si l'on fixe le seuil à 10 % de fausses alertes sur visages neutres
    q = np.quantile(p, .9); pc = sig(a * d["z"] + b)
    o["seuil_neutre_90"] = {"sensibilite_clinique": float((pc >= q)[d["y"] == 1].mean()), "specificite_clinique": float((pc < q)[d["y"] == 0].mean())}
    return o


if __name__ == "__main__":
    t = time.time(); M = {"A2": an.un_modele("A2_principal")[1]}
    M["bout_en_bout"] = an.bout("A2_bout_corrige")[1]
    M["differences_auc"] = dict([an.comparer("A2_principal", f"{b}_principal") for b in ("A", "R1", "R2", "B-zero")])
    A, B = an.lire("A2_bout_corrige"), an.lire("A_bout_corrige"); y, g = A["y"], A["g"]
    m = lambda D, i: np.mean([auc(y[i], q[i]) for q in D["p"][1:]])
    dd = [m(A, i) - m(B, i) for i in tirages(g, 500)]; M["differences_auc"]["A2_bout_corrige - A_bout_corrige"] = [float(m(A, np.arange(len(y))) - m(B, np.arange(len(y)))), *ic(dd)]
    M["fausses_alertes"] = {k: fausses_alertes(k) for k in ("A", "A2")}
    d = pd.read_csv(an.R / "detecteur_races.csv"); r = np.random.default_rng(0)
    M["detecteur_races"] = {k: {"n": len(v), "nme_mediane": [float(np.median(v)), *ic([np.median(r.choice(v, len(v))) for _ in range(2000)])], "echecs": float((v > 10).mean())}
                            for k, v in [("ensemble", d.nme.to_numpy()), *[(k, x.nme.to_numpy()) for k, x in d.groupby("race")]]}
    (an.R / "metriques_a2.json").write_text(json.dumps(M, indent=1, ensure_ascii=False), encoding="utf-8")
    f = lambda v: "%.3f [%.3f ; %.3f]" % tuple(v)
    for k in ("A2", "bout_en_bout"): print(k, {q: f(v) for q, v in M[k].items() if isinstance(v, list)}, M[k].get("exactitude_par_chat_moy_ecart_type_seuil_0.5"))
    print({k: f(v) for k, v in M["differences_auc"].items()})
    for k, v in M["fausses_alertes"].items(): print(k, f(v["ensemble"]["taux"]), "clin", round(v["clinique_non_douleur_hors_pli"], 3), {c: f(x["taux"]) for c, x in v["crane"].items()}, {c: round(x["taux"][0], 2) for c, x in v["race"].items()}, v["seuil_neutre_90"])
    print({k: f(v["nme_mediane"]) for k, v in M["detecteur_races"].items()}, M["detecteur_races"]["ensemble"]["echecs"], f"{time.time()-t:.0f}s")

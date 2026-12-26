"""Addendum 13 : retirer le décalage d'indice propre à la race ou à la forme du crâne.   python -m src.races -> results/races.json"""
import json
import numpy as np, pandas as pd
from .donnees import RACINE
from .modele_final import charger, lineaire
from .neutres import charger_neutres


def donnees():
    m = charger(); X, t = charger_neutres(); a, b = m["platt"]
    d = pd.read_csv(RACINE / "results" / "robustesse_races.csv", keep_default_na=False); d = d[d.espece == "chat"].copy()
    d["p"] = pd.to_numeric(d.p, errors="coerce"); d["nom"] = d.fichier.str.replace(".jpg", "", regex=False)
    t = t.assign(z=lineaire(X, m, detecte=False))
    pref = t.noms.str.rsplit("_", n=1).str[0]                                        # nom Oxford -> code de race de Finka
    code = {r: t.race[pref == r].mode()[0] for r in d.race.unique() if (pref == r).any()}
    e = d.dropna(subset=["p"]).copy(); e["code"] = e.race.map(code); e["z"] = (np.log(e.p / (1 - e.p)) - b) / a
    e["crane"] = e.code.map(t.drop_duplicates("race").set_index("race").crane)
    return m, t[~t.noms.isin(set(d.nom))], e, code


def taux(app, e, col, m, det=False):
    """Signalements par race ; col : None (outil actuel), 'crane' ou 'race'."""
    u = m["reponses"]["1"]; z = e.z.to_numpy()
    if col:
        g = app.groupby(col).z.mean(); dec = g - app.z[app.race == "Dsh"].mean(); z = z - e["code" if col == "race" else col].map(dec).to_numpy()
    w = (z - m["echelle"][0]) / m["echelle"][1]; h = w >= u["seuil"] + u["marge"]; inc = np.abs(w - u["seuil"]) < u["marge"]
    r = pd.Series(h).groupby(e.race.to_numpy()).mean()
    return (r, float(inc.mean()), dec.round(3).to_dict() if col else {}) if det else (r.std(), r.mean())


NOMS = {"Aby": "Abyssin", "Ben": "Bengal", "Rub": "Bleu russe", "Bom": "Bombay", "Bsh": "British Shorthair", "Mac": "Maine Coon", "Egm": "Mau égyptien",
        "Per": "Persan", "Rag": "Ragdoll", "Bir": "Sacré de Birmanie", "Sph": "Sphynx"}


def deployer(m):
    """Décalages en service, sur tous les visages neutres. Seulement les 11 races dont la correction a été vérifiée sur d'autres photos."""
    X, t = charger_neutres(); g = pd.Series(lineaire(X, m, detecte=False)).groupby(t.race.to_numpy()).mean()
    return {k: {"nom": n, "decalage": round(float(g[k] - g["Dsh"]), 4), "plate": k == "Per"} for k, n in NOMS.items()}


if __name__ == "__main__":
    m, app, e, code = donnees(); print("races sans annotation neutre :", sorted(set(e.race) - set(code)), "| apprentissage", len(app), "test", len(e))
    e = e.dropna(subset=["code"]); R = np.random.default_rng(0); M = {None: "actuel", "crane": "C1", "race": "C2"}; o = {}; B = {k: [] for k in M}
    ga, ge = [np.flatnonzero(app.race == r) for r in app.race.unique()], [np.flatnonzero(e.race == r) for r in e.race.unique()]
    for _ in range(1000):
        i, j = (app.iloc[np.concatenate([R.choice(v, len(v)) for v in ga])], e.iloc[np.concatenate([R.choice(v, len(v)) for v in ge])])
        for k in M: B[k].append(taux(i, j, k, m))
    for k, n in M.items():
        r, inc, dec = taux(app, e, k, m, True); v = np.array(B[k]) - np.array(B[None])
        o[n] = {"ecart_type": r.std(), "moyenne": r.mean(), "incertain": inc, "par_race": r.round(3).to_dict(), "decalage": dec,
                "diff_ecart_type": np.percentile(v[:, 0], [1.25, 98.75]).tolist(), "diff_moyenne": np.percentile(v[:, 1], [1.25, 98.75]).tolist()}
    o["n"] = {"apprentissage": len(app), "test": len(e)}
    (RACINE / "results" / "races.json").write_text(json.dumps(o, indent=1, ensure_ascii=False), encoding="utf-8"); print(json.dumps(o, ensure_ascii=False, indent=0))

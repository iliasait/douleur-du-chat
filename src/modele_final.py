"""Modèle déployé (A2 et correction de convention, 25 chats) exporté en JSON, et chaîne photo -> score avec refus motivés.
Export : python -m src.modele_final"""
from __future__ import annotations
import json
import cv2
import numpy as np
from .donnees import RACINE
from .geometrie import aligner, procruste_generalise
from .evaluation import sig
from .vision import pose

FICHIER = RACINE / "models" / "modele.json"
PART_MARGE = 0.5        # part de la marge d'incertitude gardée, choix d'usage (addendum 12) : 1 = plus sûr, 0 = répond toujours
REGIONS = {"oreilles": range(23, 33), "yeux": [2, *range(4, 13), *range(37, 43)],
           "museau": [1, 3, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 34, 35, 43, 44, 45, 46],
           "joues et moustaches": [33, 36, 47, 48]}
AVERTISSEMENT = ("Prototype de recherche. Aide au repérage, pas un diagnostic. "
                 "Un résultat rassurant n'exclut pas une douleur : en cas de doute, consultez un vétérinaire.")


def exporter():
    from .bout_en_bout import ref_neutre
    from .correction import apprendre
    from .experience import donnees
    from .evaluation import platt_et_seuil
    from .detecteur_eval import images_test
    from .modeles import formes_catflw
    from .neutres import A2
    X, y, g, _ = donnees("principal")
    m = A2().ajuster(X, y, g); ref, w, b0 = m.m
    ref0 = ref_neutre(); (cB, cb), choix, _ = apprendre(ref0)
    # Calibration et seuil par usage : scores hors pli (chat exclu) avec les écarts réels du détecteur (src.usages).
    d = np.load(RACINE / "results" / "usages_scores.npz"); us = {}
    for n, k, j in (("1", "S0", 0), ("3", "S1", 1)):
        S = d[k]; a, b, _ = platt_et_seuil(S.ravel(), np.tile([1, 0, 0], S.size // 3))
        # seuil : médiane des 25 seuils internes, ceux-là mêmes dont la fiabilité a été mesurée
        us[n] = {"platt": [a, b], "seuil": float(sig(a * np.median(d["s"][:, j]) + b))}
    # Réponses pour 1 à 5 photos (addendum 11) : scores réduits, seuil et marge médians des 25 plis de src.hypotheses.
    h = np.load(RACINE / "results" / "hypotheses_scores.npz"); o = m.logit(X); rep = {}
    for i in range(5):
        S = h["S"][:, i]; pa, pb, _ = platt_et_seuil(S.ravel(), np.tile([1, 0, 0], S.size // 3))
        rep[str(i + 1)] = {"platt": [pa, pb], "seuil": float(np.median(h["s"][:, i])), "marge": PART_MARGE * float(np.median(h["marge"][:, i]))}
    # Plausibilité : ACP des formes CatFLW d'entraînement (les 311 images de test sont exclues).
    formes_catflw(); cache = np.load(RACINE / "data" / "catflw" / "reperes.npz")
    test = {p.stem for p in images_test()}
    F = cache["X"][[n not in test for n in cache["noms"]]]
    A, rp = procruste_generalise(F); V = A.reshape(len(A), -1); mu = V.mean(0)
    _, S, C = np.linalg.svd(V - mu, full_matrices=False); C = C[:20]; var = S[:20] ** 2 / len(V)
    pl = {"ref": rp, "mu": mu, "C": C, "var": var}
    sortie = {"modele": "A2", "ref": ref, "w": w, "b": b0, "params": m.params, **us["1"], "usages": us, "reponses": rep, "echelle": [float(o.mean()), float(o.std())],
              "ref0": ref0, "corr_B": cB, "corr_b": cb, "correction": choix,
              "prevalence_entrainement": 1 / 3, "moyenne": aligner(X, ref).mean(0),
              "plausibilite": {**pl, "max": float(np.quantile(_distance(F, pl), 0.99))},
              "lacet_max": float(np.quantile(np.abs(pose(X)[1]), 0.99)), "taille_min": 60, "roulis_max": 45}
    FICHIER.write_text(json.dumps(sortie, default=lambda v: np.asarray(v).tolist()), encoding="utf-8")
    return sortie


def _distance(X, pl):
    V = aligner(X, pl["ref"]).reshape(len(X), -1) - pl["mu"]
    Z = V @ pl["C"].T
    r = ((V - Z @ pl["C"]) ** 2).sum(1)
    return np.sqrt((Z ** 2 / pl["var"]).sum(1) + r / (pl["var"][-1]))


def charger():
    m = json.loads(FICHIER.read_text(encoding="utf-8"))
    for k in ("ref", "w", "moyenne", "ref0", "corr_B", "corr_b"):
        m[k] = np.array(m[k])
    m["plausibilite"] = {k: np.array(v) if isinstance(v, list) else v for k, v in m["plausibilite"].items()}
    return m


def forme(X, m, detecte=True):
    """Forme alignée ; detecte=True convertit d'abord les repères automatiques vers la convention de Finka."""
    X = np.asarray(X, float)
    if detecte:
        A = aligner(X, m["ref0"])
        X = A + (A.reshape(len(A), 96) @ m["corr_B"].T + m["corr_b"]).reshape(-1, 48, 2)
    return aligner(X, m["ref"])


def lineaire(X, m, detecte=True):
    return forme(X, m, detecte).reshape(len(X), -1) @ m["w"] + m["b"]


def scorer(X, m, detecte=True):
    """Score calibré d'une photo, à la prévalence de calibration (1/3)."""
    return sig(m["platt"][0] * lineaire(X, m, detecte) + m["platt"][1])


def combiner(z, m):
    """Moyenne de 1 à 5 photos d'un même chat. reponse : douleur, rien, ou incertain si le score est trop près du seuil."""
    u = m["reponses"][str(min(len(z), 5))]; v = float(np.mean(z)); w = (v - m["echelle"][0]) / m["echelle"][1]; f = lambda x: float(sig(u["platt"][0] * x + u["platt"][1]))
    return {"p": f(w), "bas": f(u["seuil"] - u["marge"]), "haut": f(u["seuil"] + u["marge"]), "p_une": float(sig(m["platt"][0] * v + m["platt"][1])),
            "reponse": "incertain" if abs(w - u["seuil"]) < u["marge"] else "douleur" if w >= u["seuil"] else "rien"}


def a_prevalence(p, m, prev):
    """Recale la probabilité sur une autre prévalence (glissement de prior)."""
    q = m["prevalence_entrainement"]
    lo = np.log(p / (1 - p)) + np.log(prev / (1 - prev)) - np.log(q / (1 - q))
    return sig(lo)


def contributions(X, m, detecte=True):
    """Part de chaque région dans l'écart au visage moyen (échelle logistique). Ce ne sont pas des scores FGS."""
    d = (forme(np.asarray(X, float)[None], m, detecte)[0] - m["moyenne"]) * m["w"].reshape(48, 2) * m["platt"][0]
    return {r: float(d[np.array(list(i)) - 1].sum()) for r, i in REGIONS.items()}


def pas_de_chat(presence):
    return presence["chat"] < 0.5 or presence["chien"] > presence["chat"]


def motif_refus(X, boite, m):
    if X is None or min(boite[2] - boite[0], boite[3] - boite[1]) < m["taille_min"]:
        return "visage_trop_petit"
    if _distance(X[None], m["plausibilite"])[0] > m["plausibilite"]["max"]:
        return "reperes_non_plausibles"
    r, l = pose(X[None])
    if abs(r[0]) > m["roulis_max"]:
        return "tete_trop_inclinee"
    if abs(l[0]) > m["lacet_max"]:
        return "visage_de_profil"
    return None


def analyser(rgb, det, m, forcer=False):
    """forcer : l'utilisateur confirme qu'il s'agit d'un chat (le filtre COCO manque souvent les Sphynx)."""
    pr = det.presence(rgb)
    if pas_de_chat(pr) and not forcer:
        return {"refus": "aucun_chat", "presence": pr}
    b, X = det.complet(rgb, pr)
    ref = motif_refus(X, b, m)
    out = {"refus": ref, "presence": pr, "boite": b, "reperes": X}
    if ref is None:
        out["z"] = float(lineaire(X[None], m)[0]); out["p"] = combiner([out["z"]], m)["p_une"]; out["contributions"] = contributions(X, m)
    return out


def signes(X, m, detecte=True):
    """Trois signes mesurés sur le visage, plus grands quand le signe est plus marqué. Retenus car ils changent nettement entre
    douleur et absence de douleur chez les 25 chats (src.signes) ; museau et moustaches ne montrent rien de mesurable."""
    A = forme(X, m, detecte); P = lambda *i: A[:, [k - 1 for k in i]].mean(1); D = lambda i, j: np.linalg.norm(P(i) - P(j), axis=1); yeux = D(5, 9)
    ang = lambda base, bout, s: np.degrees(np.arctan2(s * (bout[:, 0] - base[:, 0]), base[:, 1] - bout[:, 1]))
    return {"oreilles_cotes": (ang(P(23, 27), P(25), -1) + ang(P(28, 32), P(30), 1)) / 2, "yeux_fermes": -(D(7, 8) / D(5, 6) + D(11, 12) / D(9, 10)) / 2,
            "oreilles_basses": -(D(25, 23) + D(30, 32)) / 2 / yeux}


def cadrage(rgb, det, m, suivi=False, echelle=1.0):
    """Scan en direct : l'image est-elle assez bonne ? Juge la qualité seule et n'utilise jamais le score de douleur.
    suivi : rgb est déjà recadrée autour du visage de l'image précédente, on saute la recherche du chat.
    echelle : petit côté du recadrage / petit côté de l'image entière. Limites pratiques, sans effet mesuré sur la précision."""
    if suivi:
        b = det.visage(rgb); X = det.reperes(rgb, b)
    else:
        pr = det.presence(rgb)
        if pas_de_chat(pr):
            return {"conseil": "aucun_chat"}
        b, X = det.complet(rgb, pr)
    h, w = rgb.shape[:2]; petit = (b[2] - b[0]) * echelle < 0.2 * min(h, w)
    ref = "visage_trop_petit" if petit else motif_refus(X, b, m); o = {"conseil": ref, "reperes": X}
    if ref is None:
        x1, y1, x2, y2 = (int(v) for v in (max(0, b[0]), max(0, b[1]), min(w, b[2]), min(h, b[3])))
        g = cv2.resize(cv2.cvtColor(rgb[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY), (160, 160), interpolation=cv2.INTER_AREA); ro, la = pose(X[None])
        o["conseil"] = ("tete_trop_inclinee" if abs(ro[0]) > 30 else "visage_de_profil" if abs(la[0]) > 0.5
                        else "sombre" if g.mean() < 45 else "flou" if cv2.Laplacian(g, cv2.CV_64F).var() < 100 else None)
    return o


if __name__ == "__main__":
    s = exporter()
    print({k: s[k] for k in ("params", "correction", "platt", "seuil", "lacet_max")}, s["plausibilite"]["max"])

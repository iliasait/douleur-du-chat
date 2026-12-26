"""Récupération des conditions cliniques T1-T4 de Finka et al. 2019.

Les fichiers publiés nomment les images cat_<i>_video_<j>, or j n'est PAS le temps clinique :
aucune permutation commune ne redonne les PC moyens publiés (S9). On retrouve la condition de chaque
vidéo en appariant, chat par chat, les PC3/PC6/PC7 moyens recalculés depuis les repères bruts (S6) et
les coefficients publiés (S2) avec les moyennes publiées par condition (S9).
Un chat n'est retenu que si la meilleure des 24 affectations est nettement plus proche que la seconde.
"""
from __future__ import annotations
import itertools
import numpy as np
import pandas as pd
from .donnees import RACINE, charger_finka, charger_scores, coefficients_acp
from .geometrie import procruste_generalise

RATIO_MIN = 2.0      # erreur(2e affectation) / erreur(1re)
PCS = ["pc3", "pc6", "pc7"]


def scores_pc(X):
    P = coefficients_acp()
    A, ref = procruste_generalise(X)
    A = A * (A * ref).sum((1, 2))[:, None, None]          # ajustement de Procruste complet (échelle cos rho)
    F = A.reshape(len(A), -1)
    F = F - F.mean(0)
    V = np.linalg.svd(F, full_matrices=False)[2][:5].reshape(5, 48, 2)
    # Orientation MorphoJ inconnue : on cherche la rotation qui superpose les axes PC1-PC5.
    def accord(t):
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        return np.abs(((V @ R.T).reshape(5, 96) * P[:, :5].T).sum(1)).sum(), R
    grille = np.linspace(0, 2 * np.pi, 7200, endpoint=False)
    R = max((accord(t) for t in grille), key=lambda r: r[0])[1]
    return (F.reshape(-1, 48, 2) @ R.T).reshape(len(F), 96) @ P[:, [2, 5, 6]]


def apparier():
    X, meta = charger_finka()
    sc = scores_pc(X)
    v = meta[["chat", "temps"]].assign(**{p: sc[:, i] for i, p in enumerate(PCS)}).groupby(["chat", "temps"]).mean()
    pub = charger_scores().set_index(["chat", "temps"])[PCS].sort_index()
    signe = 1.0
    res = {}
    for s in (1.0, -1.0):          # signe global des axes (convention MorphoJ)
        lignes = []
        for chat in pub.index.unique("chat"):
            a, b = v.loc[chat], pub.loc[chat]
            c = sorted((float(np.sqrt(((s * a.values - b.loc[list(p)].values) ** 2).mean())), p)
                       for p in itertools.permutations(b.index, len(a)))
            lignes.append({"chat": chat, "videos": tuple(a.index), "conditions": c[0][1],
                           "erreur": c[0][0], "erreur_2e": c[1][0], "ratio": c[1][0] / c[0][0]})
        res[s] = pd.DataFrame(lignes)
    signe = min(res, key=lambda s: res[s].erreur.mean())
    t = res[signe]
    t["retenu"] = t.ratio >= RATIO_MIN
    x = np.array([signe * v.loc[(r.chat, i)].values for r in t.itertuples() for i in r.videos])
    y = np.array([pub.loc[(r.chat, j)].values for r in t.itertuples() for j in r.conditions])
    corr = {p: float(np.corrcoef(x[:, i], y[:, i])[0, 1]) for i, p in enumerate(PCS)}
    return t, corr


def jeu_etiquete():
    """(X, meta) avec condition 1-4 et score Botucatu, chats ambigus et sans S9 exclus."""
    t, _ = apparier()
    t = t[t.retenu]
    corresp = {(r.chat, i): j for r in t.itertuples() for i, j in zip(r.videos, r.conditions)}
    X, meta = charger_finka()
    meta = meta.rename(columns={"temps": "video"})
    meta["T"] = [corresp.get((c, v), 0) for c, v in zip(meta.chat, meta.video)]
    bot = charger_scores().set_index(["chat", "temps"]).botucatu
    ok = meta["T"].to_numpy() > 0
    X, meta = X[ok], meta[ok].reset_index(drop=True)
    meta["botucatu"] = [bot[(c, k)] for c, k in zip(meta.chat, meta["T"])]
    return X, meta


if __name__ == "__main__":
    t, corr = apparier()
    t.to_csv(RACINE / "results" / "appariement_conditions.csv", index=False)
    print(t.round(6).to_string()); print(corr)
    X, m = jeu_etiquete()
    print(len(X), m.chat.nunique()); print(m.groupby("T").agg(n=("chat", "size"), chats=("chat", "nunique")))

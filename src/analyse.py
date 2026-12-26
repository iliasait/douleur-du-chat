"""python -m src.analyse : tous les chiffres du rapport -> results/metriques.json et figures."""
import json, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as auc
from .donnees import RACINE
from .evaluation import intervalles, mesures, par_chat, tirages, ece
from .experience import donnees

R = RACINE / "results"
lire = lambda n: dict(np.load(R / f"pred_{n}.npz", allow_pickle=True))
ic = lambda v: np.nanpercentile(v, [2.5, 97.5]).tolist()


def un_modele(n):
    d = lire(n)
    o = intervalles(d["y"], d["p"], d["s"], d["g"])
    o["exactitude_par_chat_moy_ecart_type_seuil_0.5"] = par_chat(d["y"], d["p"], d["g"])
    o["n"], o["n_douleur"], o["chats"] = len(d["y"]), int(d["y"].sum()), len(set(d["g"]))
    return n, o


def bout(n):
    """Moyenne sur 10 tirages d'erreurs de détecteur ; IC par bootstrap de chats."""
    d = lire(n); y, g, s = d["y"], d["g"], d["s"]
    f = lambda i: pd.DataFrame([mesures(y[i], q[i], s[i], complet=False) for q in d["p"][1:]]).mean()
    b = pd.DataFrame([f(i) for i in tirages(g, 400)]); m = f(np.arange(len(y)))
    return n, {k: [float(m[k]), *ic(b[k])] for k in m.index}


def comparer(a, b, cle="p"):
    A, B = lire(a), lire(b); y = A["y"]
    assert (y == B["y"]).all() and (A["g"] == B["g"]).all()
    d = [auc(y[i], A[cle][i]) - auc(y[i], B[cle][i]) for i in tirages(A["g"])]
    return f"{a} - {b}", [float(auc(y, A[cle]) - auc(y, B[cle])), *ic(d)]


def replique_feighelstein(graine):
    """Protocole publié au plus près : classes équilibrées, un chat exclu, décision argmax, sans calibration."""
    from .modeles import MLPFeighelstein
    X, y, g, _ = donnees("principal"); r = np.random.default_rng(graine)
    i = np.sort(np.concatenate([np.flatnonzero(y == 1), r.choice(np.flatnonzero(y == 0), y.sum(), replace=False)]))
    X, y, g = X[i], y[i], g[i]; z = np.zeros(len(y))
    for c in np.unique(g):
        z[g == c] = MLPFeighelstein(graine).ajuster(X[g != c], y[g != c], g[g != c]).logit(X[g == c])
    return par_chat(y, z, g, 0.0)


def intra_chat():
    """Exploratoire (non prévu au protocole) : le chat comparé à lui-même."""
    d = lire("A_T2vT3"); u = np.unique(d["g"])
    a = np.array([auc(d["y"][d["g"] == c], d["z"][d["g"] == c]) for c in u])
    r = np.random.default_rng(0)
    return {"auc_poolee": float(auc(d["y"], d["z"])), "auc_intra_chat": [float(a.mean()), *ic([r.choice(a, len(a)).mean() for _ in range(2000)])]}


def reference_propre():
    """Exploratoire : score T2/T3 moins le score moyen du même chat avant chirurgie (T1), chat exclu de l'entraînement."""
    d = lire("A_principal"); z, y, g, T = d["z"], d["y"], d["g"], d["T"]
    ok = T != 1
    base = np.array([z[(g == c) & (T == 1)].mean() for c in g])
    y, g, a, b = y[ok], g[ok], z[ok], (z - base)[ok]
    D = [(auc(y[i], a[i]), auc(y[i], b[i])) for i in tirages(g)]; D = np.array(D)
    return {"sans_reference": [float(auc(y, a)), *ic(D[:, 0])], "avec_reference_T1": [float(auc(y, b)), *ic(D[:, 1])],
            "difference": [float(auc(y, b) - auc(y, a)), *ic(D[:, 1] - D[:, 0])]}


def sous_groupes():
    s = np.load(R / "detecteur_catflw.npz"); n = s["nme"]; o = {}
    r = np.random.default_rng(0)
    def res(m):
        v = n[m]; b = [np.median(r.choice(v, len(v))) for _ in range(1000)]
        return {"n": int(m.sum()), "nme_mediane": [float(np.median(v)), *ic(b)], "echecs_sup_10": float((v > 10).mean())}
    o["ensemble"] = res(np.ones(len(n), bool))
    q = np.quantile(s["lum_face"], [1/3, 2/3])
    o["robe/visage sombre"], o["robe/visage moyen"], o["robe/visage clair"] = res(s["lum_face"] < q[0]), res((s["lum_face"] >= q[0]) & (s["lum_face"] < q[1])), res(s["lum_face"] >= q[1])
    f = s["lum_fond"]; q = np.nanquantile(f, [1/3, 2/3])
    o["scène sombre"], o["scène claire"] = res(f < q[0]), res(f >= q[1])
    a = np.abs(s["roulis"]); l = np.abs(s["lacet"])
    o["roulis < 15°"], o["roulis 15-45°"], o["roulis > 45°"] = res(a < 15), res((a >= 15) & (a <= 45)), res(a > 45)
    q = np.quantile(l, 2/3); o["face"], o["plus de profil (tiers sup.)"] = res(l < q), res(l >= q)
    q = np.quantile(s["taille"], 1/3); o["petit visage (tiers inf.)"] = res(s["taille"] < q)
    o["nme_moyenne_boite_ideale"] = float(s["nme_ideal"].mean()); o["une_passe_echecs"] = float((~(s["nme_simple"] <= 10)).mean())
    return o


def tableaux_photos():
    from .modele_final import charger
    seuil = charger()["seuil"]; o = {}
    d = pd.read_csv(R / "robustesse_races.csv", keep_default_na=False); d["p"] = pd.to_numeric(d.p, errors="coerce")
    r = np.random.default_rng(0)
    c = d[d.espece == "chat"]
    for k, x in c.groupby("race"):
        v = x.p.dropna().to_numpy()
        o[k] = {"n": len(x), "refus": float((x.refus != "").mean()), "chat_non_vu": float((x.refus == "aucun_chat").mean()), "n_scores": len(v),
                "alertes": int((v >= seuil).sum()), "indice_median": [float(np.median(v)), *ic([np.median(r.choice(v, len(v))) for _ in range(1000)])]}
    v = c.p.dropna(); k = d[d.espece == "chien"]
    o["_ensemble"] = {"n": len(c), "refus": float((c.refus != "").mean()), "n_scores": len(v), "taux_alerte": float((v >= seuil).mean())}
    o["_chiens"] = {"n": len(k), "acceptes_a_tort": int((k.refus == "").sum())}
    q = pd.read_csv(R / "robustesse_perturbations.csv", keep_default_na=False); q["p"] = pd.to_numeric(q.p, errors="coerce")
    b = q[q.perturbation == "aucune"].set_index("fichier").p.dropna(); P = {"_n": len(b)}
    for k, x in q[q.perturbation != "aucune"].groupby("perturbation", sort=False):
        x = x.set_index("fichier").p.reindex(b.index); ok = x.notna()
        P[k] = {"refus": float(1 - ok.mean()), "ecart_moyen": float(np.abs(x - b)[ok].mean()), "correlation": float(np.corrcoef(x[ok], b[ok])[0, 1])}
    return o, P


def figures(M):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})
    d = lire("A2_principal"); b = lire("A2_bout_corrige"); y = d["y"]
    f, a = plt.subplots(1, 3, figsize=(11.5, 3.6))
    for p, n, c in ((d["p"], "repères manuels", "#1f5fa8"), (b["p"][1:].ravel(), "avec erreurs du détecteur", "#c4552d")):
        yy = np.tile(y, len(p) // len(y)); x = roc_curve(yy, p); a[0].plot(x[0], x[1], c=c, label=f"{n} (AUC {auc(yy, p):.2f})")
        i = np.array_split(np.argsort(p), 8); a[1].plot([p[j].mean() for j in i], [yy[j].mean() for j in i], "o-", c=c, label=n)
    a[0].plot([0, 1], [0, 1], "k:", lw=1); a[0].set(title="Courbe ROC, chat exclu", xlabel="1 - spécificité", ylabel="Sensibilité"); a[0].legend(frameon=False, fontsize=8)
    a[1].plot([0, 1], [0, 1], "k:", lw=1); a[1].set(title="Calibration", xlabel="Probabilité prédite", ylabel="Fréquence observée", xlim=(0, .9), ylim=(0, .9)); a[1].legend(frameon=False, fontsize=8)
    n = ["A2_principal", "A_principal", "B-zero_principal", "R2_principal", "B-pre_principal", "R1_principal"]
    for i, k in enumerate(n[::-1]):
        v = M["modeles"][k]["auc"]; a[2].plot(v[1:], [i, i], c="#555"); a[2].plot(v[0], i, "o", c="#1f5fa8")
    a[2].set_yticks(range(6), ["R1 Feighelstein", "B préentraîné", "R2 XGBoost", "B de zéro", "A (protocole initial)", "A2 (déployé)"]); a[2].axvline(.5, c="k", ls=":", lw=1); a[2].set(title="AUC et IC 95 % par chat", xlim=(.45, .85))
    f.tight_layout(); f.savefig(R / "fig_performance.png", dpi=140)


def main():
    t = time.time(); M = {}
    noms = [f"{m}_principal" for m in ("A2", "A", "B-pre", "B-zero", "R1", "R2")] + ["A_principal_aleatoire", "A_T2vT1", "A_T2vT3", "A_T2vTous", "R1_T2vT1"]
    with ProcessPoolExecutor(8) as ex:
        F = [ex.submit(un_modele, n) for n in noms]; B = [ex.submit(bout, n) for n in ("A_bout_corrige", "A2_bout_corrige", "A2_bout_brut")]
        C = [ex.submit(comparer, f"{a}_principal", f"{b}_principal") for a, b in (("A", "R1"), ("A", "R2"), ("A", "B-zero"), ("A", "B-pre"), ("B-pre", "B-zero"))]
        C.append(ex.submit(comparer, "A_principal_aleatoire", "A_principal"))
        S = [ex.submit(replique_feighelstein, i) for i in range(5)]
        M["modeles"] = dict(f.result() for f in F); M["bout_en_bout"] = dict(f.result() for f in B); M["differences_auc"] = dict(f.result() for f in C)
        r = [f.result() for f in S]
    M["replique_feighelstein_equilibree"] = {"exactitude_par_chat_5_graines": [x[0] for x in r], "moyenne": float(np.mean([x[0] for x in r])), "ecart_type_entre_chats": float(np.mean([x[1] for x in r]))}
    M["exploratoire"] = {"intra_chat_T2vT3": intra_chat(), "reference_T1": reference_propre()}
    M["detecteur"] = sous_groupes(); M["races"], M["perturbations"] = tableaux_photos()
    (R / "metriques.json").write_text(json.dumps(M, indent=1, ensure_ascii=False), encoding="utf-8")
    figures(M); print(f"{time.time()-t:.0f}s"); return M


if __name__ == "__main__":
    M = main(); f = lambda v: "%.3f [%.3f ; %.3f]" % tuple(v)
    for n, d in {**M["modeles"], **M["bout_en_bout"]}.items():
        print(f"\n{n}"); print("  ", " | ".join(f"{k} {f(v)}" for k, v in d.items() if isinstance(v, list)), d.get("exactitude_par_chat_moy_ecart_type_seuil_0.5"))
    print(json.dumps({k: M[k] for k in ("differences_auc", "replique_feighelstein_equilibree", "exploratoire", "detecteur")}, indent=0, ensure_ascii=False, default=float))

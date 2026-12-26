"""Figures du PDF, tracées depuis results/.   python -m docs.pdf.figures"""
import json
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from src.donnees import RACINE
from src.modele_final import charger, forme
from src.neutres import charger_neutres
from src import experience
R, F = RACINE / "results", RACINE / "docs" / "pdf" / "fig"; J = lambda n: json.loads((R / n).read_text(encoding="utf-8"))
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1,
                     "xtick.major.width": .6, "ytick.major.width": .6, "legend.frameon": False, "legend.fontsize": 7, "hatch.linewidth": .5, "savefig.bbox": "tight", "savefig.pad_inches": .02})
v = lambda x, n=2: f"{x:.{n}f}".replace(".", ","); fr = plt.FuncFormatter(lambda x, _: f"{x:.1f}".replace(".", ",")); pc = plt.FuncFormatter(lambda x, _: f"{100*x:.0f} %")
L = [[23, 24, 25, 26, 27], [28, 29, 30, 31, 32], [5, 7, 6, 8, 5], [10, 11, 9, 12, 10], [27, 28], [23, 5], [32, 9], [23, 33], [32, 36], [33, 47, 22, 21], [36, 48, 20, 19], [6, 13], [10, 14], [13, 14], [13, 17, 14], [17, 18], [21, 18, 19], [21, 1, 19]]
def visage(a, P, c, **k):
    for l in L: a.plot(*P[np.array(l) - 1].T, color=c, **k)
def fin(n): plt.savefig(F / n); plt.close()

# 1. repères sur photo, et déformation moyenne en cas de douleur
X, m = charger_neutres(); P = X[(m.noms == "Abyssinian_141").to_numpy()][0]; im = Image.open(RACINE / "data/oxford_pet/images/Abyssinian_141.jpg").convert("L")
M = charger(); Xf, y, g, _ = experience.donnees("principal"); A = forme(Xf, M, False)
q0 = np.mean([A[(g == c) & (y == 0)].mean(0) for c in np.unique(g)], 0); q1 = np.mean([A[(g == c) & (y == 1)].mean(0) for c in np.unique(g)], 0); D = q1 - q0
f, a = plt.subplots(1, 2, figsize=(7.1, 3.1)); a[0].imshow(im, cmap="gray", vmin=-30, vmax=255); a[0].set_xlim(15, 350); a[0].set_ylim(385, 60); visage(a[0], P, "white", lw=.8); a[0].scatter(*P.T, s=9, c="white", edgecolors="black", linewidths=.6, zorder=3); a[0].set_title("(a) Les 48 repères", fontsize=8)
visage(a[1], q0, "0.6", lw=.8, ls="--"); visage(a[1], q0 + 3 * D, "black", lw=1); a[1].invert_yaxis(); a[1].set_aspect("equal"); a[1].set_title("(b) Déformation moyenne, amplifiée 3 fois", fontsize=8)
a[1].plot([], [], c="0.6", ls="--", lw=.8, label="sans douleur"); a[1].plot([], [], c="black", label="avec douleur"); a[1].legend(loc="lower right", bbox_to_anchor=(1.12, -.06)); [b.axis("off") for b in a]; fin("visage.pdf")

# 2. nombre de photos ; compromis précision et réponses
U = J("reponses.json")["usages"]; f, a = plt.subplots(1, 2, figsize=(7.1, 2.3)); x = np.arange(1, 6); E = np.array([U[str(i)]["exactitude_equilibree"] for i in x])
a[0].bar(x, E[:, 0], .6, color="white", edgecolor="black", hatch="////", lw=.7); a[0].errorbar(x, E[:, 0], [E[:, 0] - E[:, 1], E[:, 2] - E[:, 0]], fmt="none", ecolor="black", capsize=3, lw=.8); a[0].axhline(.5, c="black", ls=":", lw=.8); a[0].text(5.45, .505, "hasard", ha="right", fontsize=7, bbox=dict(fc="white", ec="none", pad=.6)); a[0].set_ylim(.4, .92)
for i, e in zip(x, E): a[0].text(i, e[2] + .012, f"{100*e[0]:.0f} %", ha="center", fontsize=7.5)
a[0].yaxis.set_major_formatter(pc); a[0].set_xlabel("Photos par séance"); a[0].set_ylabel("Exactitude équilibrée"); a[0].set_title("(a) Quand l'outil répond", fontsize=8)
h = np.load(R / "hypotheses_scores.npz"); S, s, d = h["S"][:, 4], h["s"][:, 4][:, None, None], h["marge"][:, 4][:, None, None]; yy = np.array([1, 0, 0]); C = []
for k in np.linspace(0, 1, 21):
    r = np.abs(S - s) >= k * d; ok = ((S >= s) == yy) & r; C.append((r.mean(), (ok[:, :, 0].sum() / r[:, :, 0].sum() + ok[:, :, 1:].sum() / r[:, :, 1:].sum()) / 2))
C = np.array(C); a[1].plot(*C.T, c="black"); a[1].set_ylim(.73, .88); a[1].set_yticks([.75, .8, .85]); a[1].set_xlim(1.03, .66)
for k, t, o in ((0, "sans marge", (-3, 32)), (10, "marge en service", (8, -9)), (20, "marge entière", (-30, -8))): a[1].plot(*C[k], "o", c="black", ms=5 if k == 10 else 4, mfc="black" if k == 10 else "white"); a[1].annotate(f"{t}\n{100*C[k][1]:.0f} %", C[k], textcoords="offset points", xytext=o, fontsize=7, va="top")
a[1].xaxis.set_major_formatter(pc); a[1].yaxis.set_major_formatter(pc); a[1].set_xlabel("Part de séances avec une réponse"); a[1].set_title("(b) Prix d'une réponse plus fréquente, 5 photos", fontsize=8); f.tight_layout(w_pad=2.5); fin("photos.pdf"); print("compromis", C[[0, 10, 20]].round(3).tolist())

# 3. surapprentissage ; nombre de repères
O = J("surentrainement.json"); N = J("nb_points.json"); f, a = plt.subplots(1, 2, figsize=(7.1, 2.1)); K = ["A2", "A3", "A", "R1", "R2", "M2", "M4"]; x = np.arange(len(K))
a[0].bar(x - .19, [O[k]["appris"] for k in K], .36, color="white", edgecolor="black", hatch="////", lw=.7, label="chats appris"); a[0].bar(x + .19, [O[k]["jamais_vus"] for k in K], .36, color="black", label="chats jamais vus"); a[0].set_xticks(x, K); a[0].set_ylim(.5, 1.12); a[0].set_yticks([.5, .6, .7, .8, .9, 1]); a[0].yaxis.set_major_formatter(fr); a[0].set_ylabel("AUC"); a[0].legend(loc="upper left", ncol=2); a[0].set_title("(a) Surapprentissage", fontsize=8)
n = sorted(map(int, N)); a[1].plot(n, [N[str(i)][0] for i in n], "o-", c="black", ms=3.5); a[1].set_xticks(n); a[1].set_ylim(.62, .77); a[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: v(x))); a[1].set_xlabel("Nombre de repères"); a[1].set_ylabel("AUC"); a[1].set_title("(b) Ajouter des repères", fontsize=8); f.tight_layout(w_pad=2.5); fin("apprentissage.pdf")

# 4. valeur prédictive positive en service
f, a = plt.subplots(figsize=(3.4, 2.2)); p = np.linspace(0, .6, 200)
for n, ls in ((1, ":"), (3, "--"), (5, "-")):
    u = U[str(n)]; o = np.load(R / "hypotheses_scores.npz"); S, s, d = o["S"][:, n - 1], o["s"][:, n - 1][:, None, None], o["marge"][:, n - 1][:, None, None] * .5; z = (S >= s) & (np.abs(S - s) >= d); vp, fp = z[:, :, 0].mean(), z[:, :, 1:].mean()
    assert abs(.05 * vp / (.05 * vp + .95 * fp) - u["vpp"]["5"]) < 1e-9; a.plot(p, p * vp / np.maximum(p * vp + (1 - p) * fp, 1e-12), ls, c="black", label=f"{n} photo" + "s" * (n > 1))
a.set_ylim(0, 1); a.set_xlim(0, .6); a.xaxis.set_major_formatter(pc); a.yaxis.set_major_formatter(pc); a.set_xlabel("Chats réellement douloureux dans la population"); a.set_ylabel("Valeur prédictive positive"); a.legend(loc="lower right"); fin("vpp.pdf")

# 5. races
r = J("races.json"); T = {"Persian": "Persan", "British_Shorthair": "British Shorthair", "Birman": "Birman", "Ragdoll": "Ragdoll", "Maine_Coon": "Maine Coon", "Russian_Blue": "Bleu russe", "Sphynx": "Sphynx", "Bombay": "Bombay", "Abyssinian": "Abyssin", "Bengal": "Bengal", "Egyptian_Mau": "Mau égyptien"}
f, a = plt.subplots(figsize=(3.4, 2.5)); K = sorted(T, key=lambda k: r["actuel"]["par_race"][k])
for i, k in enumerate(K):
    p, q = r["actuel"]["par_race"][k], r["C2"]["par_race"][k]; a.plot([p, q], [i, i], c="0.6", lw=.8, zorder=1); a.scatter(p, i, s=20, c="white", edgecolors="black", linewidths=.8, zorder=2, label="avant" if not i else None); a.scatter(q, i, s=20, c="black", zorder=3, label="après" if not i else None)
a.set_yticks(range(len(K)), [T[k] for k in K]); a.set_xlim(0, .85); a.xaxis.set_major_formatter(pc); a.set_xlabel("Signalements sur une photo ordinaire"); a.legend(loc="lower right"); fin("races.pdf")

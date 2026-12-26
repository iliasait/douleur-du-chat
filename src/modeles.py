"""Les quatre modèles comparés. Chacun expose ajuster(X, y, groupes) puis logit(X)."""
from __future__ import annotations
import json
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from .donnees import RACINE
from .geometrie import aligner, procruste_generalise

EPS = 1e-6
logit = lambda p: np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))


class ACPLogistique:
    """Approche A : Procruste + ACP + logistique L2. Hyperparamètres choisis par CV interne groupée."""
    GRILLE = [(k, C) for k in (10, 20, 40) for C in (0.003, 0.03, 0.3)]

    def __init__(self, k=None, C=None):
        self.k, self.C = k, C

    def _fit(self, X, y, k, C):
        A, ref = procruste_generalise(X)
        F = A.reshape(len(A), -1)
        acp = PCA(k, random_state=0).fit(F)
        Z = acp.transform(F)
        sd = Z.std(0)
        clf = LogisticRegression(alpha=1 / C, class_weight="balanced", max_iter=2000).fit(Z / sd, y)
        # Un seul vecteur de poids sur les 96 coordonnées : le modèle s'exporte en JSON, sans pickle.
        w = (clf.coef_[0] / sd) @ acp.components_
        return {"ref": ref, "w": w, "b": float(clf.intercept_[0] - w @ acp.mean_)}

    @staticmethod
    def _score(m, X):
        return aligner(X, m["ref"]).reshape(len(X), -1) @ m["w"] + m["b"]

    def ajuster(self, X, y, g):
        if self.k is None:
            plis = list(GroupKFold(5).split(X, y, g))
            notes = {}
            for k, C in self.GRILLE:
                oof = np.zeros(len(y))
                for a, b in plis:
                    oof[b] = self._score(self._fit(X[a], y[a], k, C), X[b])
                notes[k, C] = roc_auc_score(y, oof)
            self.k, self.C = max(notes, key=notes.get)
        self.m = self._fit(X, y, self.k, self.C)
        return self

    def logit(self, X):
        return self._score(self.m, X)


# --- R2 : descripteurs géométriques + XGBoost -------------------------------------------------
P = lambda X, i: X[:, i - 1]                       # numérotation 1-48 des articles
D = lambda X, i, j: np.linalg.norm(P(X, i) - P(X, j), axis=1)


def descripteurs(X):
    """Rapports et angles par unité d'action FGS (oreilles, yeux, museau, moustaches/joues)."""
    X = np.asarray(X, float)
    io = np.linalg.norm((P(X, 5) + P(X, 6)) / 2 - (P(X, 9) + P(X, 10)) / 2, axis=1)
    axe = (P(X, 9) + P(X, 10)) / 2 - (P(X, 5) + P(X, 6)) / 2
    ang = lambda i, j: _angle(P(X, j) - P(X, i), axe)
    f = {
        "oeil_ouv_d": D(X, 7, 8) / D(X, 5, 6), "oeil_ouv_g": D(X, 11, 12) / D(X, 9, 10),
        "oeil_larg_d": D(X, 5, 6) / io, "oeil_larg_g": D(X, 9, 10) / io,
        "pupille_d": D(X, 37, 38) / D(X, 5, 6), "pupille_g": D(X, 41, 42) / D(X, 9, 10),
        "oreille_pointes": D(X, 25, 30) / io, "oreille_bases": D(X, 27, 28) / io,
        "oreille_ext": D(X, 23, 32) / io, "oreille_ratio": D(X, 25, 30) / D(X, 27, 28),
        "oreille_long_d": D(X, 25, 27) / io, "oreille_long_g": D(X, 30, 28) / io,
        "oreille_larg_d": D(X, 23, 27) / io, "oreille_larg_g": D(X, 32, 28) / io,
        "oreille_ang_d": ang(27, 25), "oreille_ang_g": ang(28, 30),
        "oreille_ang_ext_d": ang(23, 25), "oreille_ang_ext_g": ang(32, 30),
        "museau_larg": D(X, 33, 36) / io, "museau_haut": D(X, 17, 3) / io,
        "museau_ratio": D(X, 33, 36) / (D(X, 17, 3) + EPS), "nez_larg": D(X, 13, 14) / io,
        "bouche_larg": D(X, 22, 20) / io, "nez_bouche": D(X, 17, 18) / io, "menton": D(X, 1, 3) / io,
        "joues_larg": D(X, 47, 48) / io, "joue_h_d": D(X, 33, 47) / io, "joue_h_g": D(X, 36, 48) / io,
        "joue_ang_d": ang(34, 33), "joue_ang_g": ang(35, 36),
        "oeil_nez_d": D(X, 6, 13) / io, "oeil_nez_g": D(X, 10, 14) / io,
        "face_haut": D(X, 27, 3) / io, "face_ratio": D(X, 23, 32) / D(X, 27, 3),
    }
    return np.stack(list(f.values()), 1), list(f)


def _angle(u, v):
    return np.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], (u * v).sum(1))


class XGBDescripteurs:
    def ajuster(self, X, y, g):
        from xgboost import XGBClassifier
        F, _ = descripteurs(X)
        self.c = XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
                               colsample_bytree=0.6, min_child_weight=5, reg_lambda=5, n_jobs=1,
                               random_state=0, scale_pos_weight=(y == 0).sum() / (y == 1).sum()).fit(F, y)
        return self

    def logit(self, X):
        return self.c.predict(descripteurs(X)[0], output_margin=True)


# --- R1 : modèle à repères de Feighelstein 2022 --------------------------------------------------
REGIONS = [([4, 5, 6, 7, 8, 37, 38, 39], (37, 38)), ([2, 9, 10, 11, 12, 40, 41, 42], (41, 42)),
           ([1, 3, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 33, 34, 35, 36, 43, 44, 45, 46, 47, 48], (17, 17)),
           (list(range(23, 33)), (27, 28))]


def multi_regions(X):
    """Yeux ramenés à l'horizontale, échelle interoculaire, puis coordonnées relatives au centre de région."""
    X = np.asarray(X, float)
    a, b = (P(X, 5) + P(X, 6)) / 2, (P(X, 9) + P(X, 10)) / 2
    v = b - a
    z = ((X - ((a + b) / 2)[:, None]) @ np.array([1, 1j])) * (v @ np.array([1, -1j]) / (v ** 2).sum(1))[:, None]
    Y = np.stack([z.real, z.imag], -1)
    S = np.zeros_like(Y)
    for pts, (i, j) in REGIONS:
        idx = np.array(pts) - 1
        S[:, idx] = Y[:, idx] - ((P(Y, i) + P(Y, j)) / 2)[:, None]
    return S.reshape(len(S), -1)


class MLPFeighelstein:
    """MLP 100-100-500, Adam 0,01, 10 époques, lots de 32, bruit multiplicatif N(1 ; 0,0005),
    meilleure époque sur 6 chats de validation : réglages publiés."""
    def __init__(self, graine=0):
        self.graine = graine

    def ajuster(self, X, y, g):
        import torch, copy
        from torch import nn
        torch.set_num_threads(1); torch.manual_seed(self.graine)
        rng = np.random.default_rng(self.graine)
        val = np.isin(g, rng.permutation(np.unique(g))[:6])
        F = multi_regions(X)
        self.sc = StandardScaler().fit(F[~val])
        t = lambda A: torch.tensor(A, dtype=torch.float32)
        Xt, yt = F[~val], torch.tensor(y[~val]).long()
        Xv, yv = t(self.sc.transform(F[val])), torch.tensor(y[val]).long()
        self.n = nn.Sequential(nn.Linear(96, 100), nn.ReLU(), nn.Linear(100, 100), nn.ReLU(),
                               nn.Linear(100, 500), nn.ReLU(), nn.Linear(500, 2))
        opt, perte, best = torch.optim.Adam(self.n.parameters(), 0.01), nn.CrossEntropyLoss(), (np.inf, None)
        for _ in range(10):
            A = np.concatenate([Xt, Xt * rng.normal(1, 0.0005, Xt.shape)]); Y = torch.cat([yt, yt])
            A = t(self.sc.transform(A))
            for i in torch.randperm(len(A)).split(32):
                opt.zero_grad(); perte(self.n(A[i]), Y[i]).backward(); opt.step()
            with torch.no_grad():
                v = float(perte(self.n(Xv), yv))
            if v < best[0]:
                best = (v, copy.deepcopy(self.n.state_dict()))
        self.n.load_state_dict(best[1])
        return self

    def logit(self, X):
        import torch
        with torch.no_grad():
            o = self.n(torch.tensor(self.sc.transform(multi_regions(X)), dtype=torch.float32))
        return (o[:, 1] - o[:, 0]).numpy()


# --- B : encodeur neuronal, préentraîné sur CatFLW ou non ----------------------------------------
def formes_catflw():
    cache = RACINE / "data" / "catflw" / "reperes.npz"
    if not cache.exists():
        dossier = RACINE / "data" / "catflw" / "CatFLW dataset" / "labels"
        f = sorted(dossier.glob("*.json"))
        np.savez_compressed(cache, noms=[p.stem for p in f],
                            X=np.array([json.loads(p.read_text())["labels"] for p in f], float))
    return np.load(cache)["X"]


def _encodeur():
    from torch import nn
    return nn.Sequential(nn.Linear(96, 128), nn.GELU(), nn.LayerNorm(128), nn.Linear(128, 32), nn.GELU())


_PRE = {}


def preentrainer(graine, epoques=150):
    """Autoencodeur débruiteur : reconstruire la forme CatFLW dont 30 % des repères sont masqués."""
    import torch
    from torch import nn
    if graine in _PRE:
        return _PRE[graine]
    torch.manual_seed(graine)
    A, ref = procruste_generalise(formes_catflw())
    F = A.reshape(len(A), -1); mu, sd = F.mean(0), F.std(0)
    Z = torch.tensor((F - mu) / sd, dtype=torch.float32)
    enc, dec = _encodeur(), nn.Linear(32, 96)
    par = [*enc.parameters(), *dec.parameters()]
    opt = torch.optim.AdamW(par, 2e-3, weight_decay=1e-3)
    for _ in range(epoques):
        for i in torch.randperm(len(Z)).split(256):
            m = (torch.rand(len(i), 48, 1) > 0.3).float().expand(-1, -1, 2).reshape(len(i), 96)
            opt.zero_grad(); ((dec(enc(Z[i] * m)) - Z[i]) ** 2).mean().backward(); opt.step()
    _PRE[graine] = (enc.state_dict(), ref, mu, sd)
    return _PRE[graine]


class ReseauForme:
    """Ensemble de 3 graines. preentraine=False : même architecture, mêmes entrées, poids aléatoires."""
    def __init__(self, preentraine=True, graines=(0, 1, 2), epoques=40):
        self.pre, self.graines, self.epoques = preentraine, graines, epoques

    def ajuster(self, X, y, g):
        import torch
        from torch import nn
        torch.set_num_threads(1)
        self.r = []
        for s in self.graines:
            etat, ref, mu, sd = preentrainer(s)
            Z = torch.tensor((aligner(X, ref).reshape(len(X), -1) - mu) / sd, dtype=torch.float32)
            t = torch.tensor(y, dtype=torch.float32)
            torch.manual_seed(100 + s)
            enc = _encodeur()
            if self.pre:
                enc.load_state_dict(etat)
            n = nn.Sequential(enc, nn.Dropout(0.3), nn.Linear(32, 1))
            opt = torch.optim.AdamW([{"params": enc.parameters(), "lr": 5e-4},
                                     {"params": n[2].parameters(), "lr": 5e-3}], weight_decay=0.05)
            perte = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((y == 0).sum() / (y == 1).sum())))
            for _ in range(self.epoques):
                for i in torch.randperm(len(Z)).split(64):
                    opt.zero_grad(); perte(n(Z[i])[:, 0], t[i]).backward(); opt.step()
            self.r.append((n.eval(), ref, mu, sd))
        return self

    def logit(self, X):
        import torch
        with torch.no_grad():
            return np.mean([n(torch.tensor((aligner(X, ref).reshape(len(X), -1) - mu) / sd,
                                           dtype=torch.float32))[:, 0].numpy() for n, ref, mu, sd in self.r], 0)


MODELES = {"A": ACPLogistique, "B-pre": lambda: ReseauForme(True), "B-zero": lambda: ReseauForme(False),
           "R1": MLPFeighelstein, "R2": XGBDescripteurs}


def _a2():
    from .neutres import A2
    return A2()


MODELES["A2"] = _a2


def _auto(nom):
    def f():
        from . import auto
        return getattr(auto, nom)()
    return f


MODELES.update({n: _auto(n) for n in ("M2", "A3", "M4")})

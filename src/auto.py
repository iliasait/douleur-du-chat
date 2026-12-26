"""Addendum 6. Modèle qui trie lui-même des milliers de chats, puis examen sur les 25 chats à étiquette réelle.
python -m src.auto M2|A3   puis   python -m src.auto bilan"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.metrics import roc_auc_score as auc
from .chats_plus import D
from .correction import appliquer, apprendre
from .donnees import RACINE
from .geometrie import aligner, procruste_generalise
from .neutres import A2, _neutres_app

PART, TOURS, GRAINES = 0.20, 2, (0, 1, 2)
CACHE = D / "reserve.npz"


def construire():
    """Réserve complète dans la convention de Finka (correction du détecteur, apprise sans étiquette de douleur)."""
    from .bout_en_bout import ref_neutre
    ref = ref_neutre(); c = apprendre(ref)[0]; z = np.load(D / "reperes.npz"); k = np.load(RACINE / "data" / "catflw" / "reperes.npz")
    X = np.concatenate([appliquer(aligner(z["X"], ref), c), appliquer(aligner(k["X"], ref), c), aligner(_neutres_app(), ref)])
    s = np.concatenate([[n.split("_")[0] for n in z["noms"]], ["catflw"] * len(k["X"]), ["finka2020"] * len(_neutres_app())])
    np.savez_compressed(CACHE, X=X, source=s); return s


_r = None
def reserve():
    global _r
    if _r is None:
        _r = np.load(CACHE)["X"]
    return _r


def reseau(F, y, w, graine):
    import torch
    torch.set_num_threads(1); torch.manual_seed(graine); r = np.random.default_rng(graine)
    m = torch.nn.Sequential(torch.nn.Linear(96, 64), torch.nn.ReLU(), torch.nn.Dropout(.3), torch.nn.Linear(64, 1))
    o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=.05); p = w / w.sum(); n = 1200
    s = torch.optim.lr_scheduler.CosineAnnealingLR(o, n); T, Y = torch.tensor(F, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    lots = r.choice(len(F), (n, 256), p=p)
    for i in lots:
        l = torch.nn.functional.binary_cross_entropy_with_logits(m(T[i])[:, 0], Y[i]); o.zero_grad(); l.backward(); o.step(); s.step()
    return m.eval()


class M2:
    def ajuster(self, X, y, g):
        U = reserve(); prof = A2().ajuster(X, y, g); self.ref = procruste_generalise(X)[1]
        F, V = self._f(X), self._f(U); self.mu, self.sd = F.mean(0), V.std(0).mean()
        F, V = (F - self.mu) / self.sd, (V - self.mu) / self.sd; note = prof.logit(U)
        for _ in range(TOURS):
            b, h = np.quantile(note, [PART, 1 - PART]); i = (note <= b) | (note >= h)
            yy = np.concatenate([y, (note[i] >= h).astype(int)]); src = np.r_[np.zeros(len(y)), np.ones(i.sum())]
            w = np.zeros(len(yy))
            for a in (0, 1):
                for c in (0, 1):                              # vraies étiquettes et tri à parts égales, classes équilibrées
                    k = (src == a) & (yy == c); w[k] = 1 / k.sum()
            self.m = [reseau(np.concatenate([F, V[i]]), yy, w, s) for s in GRAINES]; note = self._z(V)
        return self

    def _f(self, X):
        return aligner(X, self.ref).reshape(len(X), -1)

    def _z(self, F):
        import torch
        with torch.no_grad():
            return np.mean([m(torch.tensor(F, dtype=torch.float32))[:, 0].numpy() for m in self.m], 0).astype(float)

    def logit(self, X):
        return self._z((self._f(X) - self.mu) / self.sd)


class A3(A2):
    """A2 dont la covariance « entre chats » vient de toute la réserve."""
    def ajuster(self, X, y, g):
        from . import neutres
        neutres._n = reserve(); return super().ajuster(X, y, g)


_l = None
def legendes():
    global _l
    if _l is None:
        from .bout_en_bout import ref_neutre
        ref = ref_neutre(); _l = appliquer(aligner(np.load(RACINE / "data" / "legendes" / "reperes.npz")["X"], ref), apprendre(ref)[0])
    return _l


class M4(M2):
    """Vraies étiquettes et légendes « malade » contre chats ordinaires, à parts égales."""
    def ajuster(self, X, y, g):
        U, P = reserve(), legendes(); self.ref = procruste_generalise(X)[1]; F, V, L = self._f(X), self._f(U), self._f(P)
        self.mu, self.sd = F.mean(0), V.std(0).mean(); n = lambda A: (A - self.mu) / self.sd
        w = np.concatenate([np.where(y == 1, 1 / (y == 1).sum(), 1 / (y == 0).sum()), np.full(len(U), 1 / len(U)), np.full(len(P), 1 / len(P))])
        yy = np.r_[y, np.zeros(len(U)), np.ones(len(P))]
        self.m = [reseau(n(np.concatenate([F, V, L])), yy, w, s) for s in GRAINES]; return self


def bilan():
    from .evaluation import mesures, tirages
    f = lambda n: np.load(RACINE / "results" / f"pred_{n}_bout_corrige.npz", allow_pickle=True)
    R = {n: f(n) for n in ("A2", "M2", "A3", "M4") if (RACINE / "results" / f"pred_{n}_bout_corrige.npz").exists()}; y, g = R["A2"]["y"], R["A2"]["g"]; tir = list(tirages(g, 1000))
    A = lambda d, i: np.mean([auc(y[i], q[i]) for q in d["p"][1:]]); tout = np.arange(len(y)); O = {}
    base = [A(R["A2"], i) for i in tir]
    for n, d in R.items():
        v = [A(d, i) for i in tir]; e = np.array(v) - base
        O[n] = {"auc": [float(A(d, tout)), *np.percentile(v, [2.5, 97.5]).tolist()], "auc_reperes_manuels": float(auc(y, d["p"][0])),
                "difference_contre_A2_ic98_3": [float(A(d, tout) - A(R["A2"], tout)), *np.percentile(e, [100 * .025 / 3, 100 - 100 * .025 / 3]).tolist()],
                **{k: float(np.mean([mesures(y, q, d["s"], complet=False)[k] for q in d["p"][1:]])) for k in ("sensibilite", "specificite", "exactitude_equilibree", "brier")}}
    s, c = np.unique(np.load(CACHE)["source"], return_counts=True); O["reserve"] = dict(zip(s.tolist(), c.tolist()))
    (RACINE / "results" / "auto.json").write_text(json.dumps(O, indent=1), encoding="utf-8")
    for k, v in O.items(): print(k, {a: np.round(b, 3).tolist() for a, b in v.items()})


def _ecart(a):
    """AUC sur les chats appris et sur les chats jamais vus."""
    from sklearn.model_selection import GroupKFold
    from .experience import donnees
    from .modeles import MODELES
    n, k = a; X, y, g, _ = donnees("principal"); tr, te = list(GroupKFold(5).split(X, y, g))[k]
    m = MODELES[n]().ajuster(X[tr], y[tr], g[tr]); return n, float(auc(y[tr], m.logit(X[tr]))), float(auc(y[te], m.logit(X[te])))


def surentrainement(noms):
    with ProcessPoolExecutor(6) as ex:
        R = list(ex.map(_ecart, [(n, k) for n in noms for k in range(5)]))
    O = {n: {"appris": float(np.mean([r[1] for r in R if r[0] == n])), "jamais_vus": float(np.mean([r[2] for r in R if r[0] == n]))} for n in noms}
    for v in O.values():
        v["ecart"] = v["appris"] - v["jamais_vus"]
    (RACINE / "results" / "surentrainement.json").write_text(json.dumps(O, indent=1), encoding="utf-8")
    for n, v in O.items(): print(n, {k: round(x, 3) for k, x in v.items()})


if __name__ == "__main__":
    t = time.time()
    if sys.argv[1] == "reserve":
        print(np.unique(construire(), return_counts=True))
    elif sys.argv[1] == "surentrainement":
        surentrainement(sys.argv[2:])
    elif sys.argv[1] == "bilan":
        bilan()

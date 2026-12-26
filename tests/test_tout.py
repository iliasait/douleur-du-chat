import io, json
import numpy as np, pytest
from PIL import Image
from src import donnees, etiquettes, evaluation as ev, experience, modeles
from src.geometrie import aligner, procruste_generalise
from src.modele_final import combiner, a_prevalence, charger, contributions, motif_refus, scorer


@pytest.fixture(scope="module")
def jeu():
    return experience.donnees("principal")


def test_finka_complet():
    X, m = donnees.charger_finka()
    assert X.shape == (932, 48, 2) and m.chat.nunique() == 29 and np.isfinite(X).all()


def test_appariement_sans_ambiguite():
    t, corr = etiquettes.apparier()
    assert len(t) == 25 and t.retenu.all() and t.ratio.min() > 5 and min(corr.values()) > 0.9999
    # le numéro de vidéo n'est pas la condition : piège du jeu publié
    assert (t.conditions != t.videos).any()


def test_procruste_invariant():
    X = np.random.default_rng(0).normal(size=(5, 48, 2)); ref = procruste_generalise(X)[1]
    a = 0.7; R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    np.testing.assert_allclose(aligner(X, ref), aligner(3.2 * X @ R.T + [10, -4], ref), atol=1e-12)


def test_plis_sans_fuite(jeu):
    X, y, g, _ = jeu
    tr = np.flatnonzero(g != "cat_1"); te = np.r_[tr[:1], np.flatnonzero(g == "cat_1")]
    with pytest.raises(AssertionError, match="fuite"):
        experience._pli(("R2", X, y, g, tr, te, True))


def test_predictions_un_chat_exclu(jeu):
    """Recalcule un pli et le compare au fichier de résultats : reproductibilité."""
    X, y, g, _ = jeu; te = g == "cat_9"
    p, s, z = ev.predire_pli(modeles.MODELES["R2"], X[~te], y[~te], g[~te], X[te])
    d = np.load(donnees.RACINE / "results" / "pred_R2_principal.npz", allow_pickle=True)
    np.testing.assert_allclose(p, d["p"][te], atol=1e-5)


def test_vpp():
    assert ev.vpp(0.9, 0.9, 0.01) == pytest.approx(0.0833333)
    assert ev.vpn(0.9, 0.9, 0.5) == pytest.approx(0.9)


def test_bootstrap_par_chat():
    g = np.repeat(["a", "b", "c"], [2, 3, 4])
    for i in ev.tirages(g, 20):
        n = {c: (g[i] == c).sum() for c in "abc"}
        assert n["a"] % 2 == 0 and n["b"] % 3 == 0 and n["c"] % 4 == 0


def test_modele_exporte(jeu):
    X, y, g, _ = jeu; m = charger()
    r = modeles.MODELES["A2"]().ajuster(X, y, g)
    np.testing.assert_allclose(scorer(X, m, False), ev.sig(m["platt"][0] * r.logit(X) + m["platt"][1]), atol=1e-6)
    p = scorer(X[:3], m, False)
    np.testing.assert_allclose(a_prevalence(p, m, m["prevalence_entrainement"]), p)
    # les contributions des quatre zones s'additionnent à l'écart au visage moyen
    lo = lambda q: np.log(q / (1 - q))
    moyen = m["platt"][0] * (m["moyenne"].ravel() @ m["w"] + m["b"]) + m["platt"][1]
    assert sum(contributions(X[0], m, False).values()) == pytest.approx(lo(p[0]) - moyen, abs=1e-6)


def test_correction_sur_photos_jamais_vues():
    """La correction de convention doit réduire erreur et biais sur la moitié test."""
    from src.bout_en_bout import ref_neutre
    from src.correction import ecarts_test, paires
    e, brut = ecarts_test(ref_neutre()); n = lambda d: np.linalg.norm(d, axis=-1).mean()
    assert n(e) < 0.75 * n(brut) and n(e.mean(0)) < 0.2 * n(brut.mean(0))
    assert 0.4 < paires()[2].test.mean() < 0.6


def test_refus():
    m = charger(); X = donnees.charger_finka()[0][0]
    assert motif_refus(X, [0, 0, 20, 20], m) == "visage_trop_petit"
    assert motif_refus(np.random.default_rng(0).uniform(0, 300, (48, 2)), [0, 0, 300, 300], m) == "reperes_non_plausibles"


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from web.app import app
    with TestClient(app) as c:
        yield c


def envoyer(client, *f):
    return client.post("/api/analyser", files=[("photos", (f"{i}.jpg", x)) for i, x in enumerate(f)])


def test_api(client):
    assert client.get("/litert/core.js").status_code == 200 and client.get("/modeles/reperes").status_code == 200
    assert client.get("/litert/wasm/litert_wasm_internal.wasm").content[:4] == b"\0asm"
    assert client.get("/modeles/autre").status_code == 404 and client.get("/litert/../certificat/cle.pem").status_code == 404
    assert client.get("/").status_code == 200 and client.get("/api/infos").json()["reference"]["usages"]["5"]
    b = io.BytesIO(); Image.new("RGB", (300, 200), "gray").save(b, "PNG"); gris = b.getvalue()
    r = envoyer(client, gris).json()
    assert r["photos"][0]["refus"] == "aucun_chat" and "indice" not in r and "pas un diagnostic" in r["avertissement"]
    assert envoyer(client, b"rien").status_code == 415
    chat = (donnees.RACINE / "data" / "oxford_pet" / "images" / "Maine_Coon_10.jpg").read_bytes()
    r = envoyer(client, chat).json()
    assert r["utilisees"] == 1 and 0 < r["indice"] < 100 and len(r["photos"][0]["reperes"]) == 48
    q = envoyer(client, chat, gris).json()                      # une photo refusée ne change pas le résultat
    assert q["utilisees"] == 1 and q["indice"] == r["indice"]
    d = envoyer(client, chat, chat).json()                      # la même photo deux fois ne compte qu'une fois
    assert d["utilisees"] == 1 and d["photos"][1]["refus"] == "doublon" and d["indice"] == r["indice"]
    im = Image.open(io.BytesIO(chat)).convert("RGB"); w, h = im.size; v = []
    for k in range(5):
        b = io.BytesIO(); im.crop((k, k, w - k, h - k)).save(b, "PNG"); v.append(b.getvalue())
    c = envoyer(client, *v).json()
    assert c["utilisees"] == 5 and c["bas"] < c["haut"] and c["niveau"] in ("faible", "incertain", "possible", "fort")
    assert envoyer(client, *[chat] * 6).status_code == 413


def test_combiner():
    """Trois réponses, zone d'incertitude autour du seuil, moyenne des photos."""
    m = charger(); mu, sd = m["echelle"]
    for n in range(1, 6):
        u = m["reponses"][str(n)]; f = lambda x: combiner([mu + sd * x] * n, m)
        assert [f(u["seuil"] + k * u["marge"])["reponse"] for k in (-1.1, -.9, .9, 1.1)] == ["rien", "incertain", "incertain", "douleur"]
        assert f(u["seuil"])["bas"] < f(u["seuil"])["p"] < f(u["seuil"])["haut"]
    assert combiner([0.5, 1.5], m)["p"] == pytest.approx(combiner([1.0, 1.0], m)["p"])


def test_reglages_deployes_donnent_le_score_affiche():
    """Le % de l'interface vient bien des scores hors pli, et la précision ne tient que sur les cas répondus."""
    from src.modele_final import PART_MARGE
    from src.reference import fiabilite
    h = np.load(donnees.RACINE / "results" / "hypotheses_scores.npz"); i = np.arange(25)[None]
    a = json.loads((donnees.RACINE / "models" / "reference.json").read_text(encoding="utf-8"))["usages"]["5"]
    b = fiabilite(h["S"][:, 4], h["s"][:, 4], PART_MARGE * h["marge"][:, 4], i)
    assert b["exactitude_equilibree"][0] == pytest.approx(a["exactitude_equilibree"][0]) and b["couverture"] == pytest.approx(a["couverture"]) and a["couverture"] < 0.9


def test_cadrage(client):
    """Le scan juge la qualité, ne renvoie jamais de score, et refuse une image sombre ou sans chat."""
    im = Image.open(donnees.RACINE / "data" / "oxford_pet" / "images" / "Abyssinian_10.jpg").convert("RGB")
    def f(i):
        b = io.BytesIO(); i.save(b, "JPEG", quality=85); return client.post("/api/cadrer", files={"image": ("s.jpg", b.getvalue())}).json()
    a = f(im); assert a["conseil"] is None and len(a["reperes"]) == 48 and set(a) == {"conseil", "reperes"}
    assert f(im.point(lambda v: v // 4))["conseil"] is not None and f(Image.new("RGB", (300, 200), "gray"))["conseil"] == "aucun_chat"


def test_race(client):
    """La race décale l'indice dans le sens mesuré ; sans race, rien ne change ; une race inconnue est refusée."""
    chat = (donnees.RACINE / "data" / "oxford_pet" / "images" / "Persian_10.jpg").read_bytes(); R = client.get("/api/infos").json()["reference"]["races"]
    f = lambda r: client.post("/api/analyser", files=[("photos", ("a.jpg", chat))], data={"race": r, "forcer": "true"})
    a = f("").json()["indice"]; assert R["Per"]["decalage"] > 0 > R["Ben"]["decalage"] and f("Per").json()["indice"] < a < f("Ben").json()["indice"]
    assert f("xx").status_code == 422


def test_signes(jeu, client):
    """Chaque signe affiché est vraiment plus marqué en cas de douleur, chez une nette majorité des 25 chats."""
    from src.modele_final import signes
    X, y, g, _ = jeu; m = charger()
    for v in signes(X, m, False).values():
        assert np.mean([v[(g == c) & (y == 1)].mean() > v[(g == c) & (y == 0)].mean() for c in np.unique(g)]) >= 0.8
    r = envoyer(client, (donnees.RACINE / "data" / "oxford_pet" / "images" / "Abyssinian_10.jpg").read_bytes()).json()
    assert len(r["signes"]) == 3 and all(0 <= s["rang"] <= 100 for s in r["signes"])

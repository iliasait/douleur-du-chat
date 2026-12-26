"""Addendum 7. python -m src.legendes collecte | catalogue | reperes | controle"""
import json, os, re, sys, time, urllib.error, urllib.parse as p, urllib.request as u
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np
from .donnees import RACINE

D = RACINE / "data" / "legendes"
Q = ["sick cat", "injured cat", "cat surgery", "cat vet sick", "wounded cat", "cat in pain", "hurt cat", "cat animal hospital", "cat stitches", "cat abscess",
     "ill cat", "cat recovering surgery", "poor sick kitty", "sick kitten", "injured kitten", "cat cone of shame", "cat post-op", "cat broken leg",
     "chat malade", "gato enfermo", "kranke Katze", "gatto malato", "injured stray cat", "cat illness"]
CHAT = re.compile(r"\b(cats?|kitt(y|ies|ens?)|feline|chats?|chatte|chaton|gat[oa]s?|gatt[oi]|gattin[oa]|katzen?|kater)\b", re.I)
MAL = re.compile(r"\b(sick(ness)?|ill(ness)?|injur(ed|y|ies)|wound(ed|s)?|hurt(s|ing)?|(in|of) pain|painful|surger(y|ies)|operation|post-?op|stitch(es|ed)|abscess|"
                 r"infect(ed|ion)|broken (leg|jaw|paw|pelvis)|fractured?|amputat\w+|cone of shame|elizabethan collar|e-?collar|recover(y|ing)|malade|bless[ée]e?|op[ée]r[ée]e?|"
                 r"enferm[oa]|herid[oa]|krank(e|er|es)?|verletzte?|malat[oa]|ferit[oa])\b", re.I)
NON = re.compile(r"\b(cat ?scan|ct scan|cat(erpillar)? tractor|catfish|statue|toy|plush|drawing|painting|tiger|lion|bobcat|cheetah|leopard|memorial|r\.?i\.?p)\b", re.I)


def collecte(maxi=175):
    """Une requête toutes les 3,3 s : reste sous la limite anonyme (20 par minute, 200 par jour)."""
    V, n = {}, 0; pages = {q: 1 for q in Q}
    while pages and n < maxi:
        for q in list(pages):
            if n >= maxi:
                break
            n += 1; time.sleep(3.3)
            try:
                r = json.load(u.urlopen(u.Request("https://api.openverse.org/v1/images/?" + p.urlencode({"q": q, "page": pages[q], "page_size": 20}), headers={"User-Agent": "research-script/1.0"}), timeout=40))
            except urllib.error.HTTPError as e:
                print("arrêt" if e.code == 429 else "fin", q, e.code, flush=True)
                if e.code == 429:                    # limite atteinte : on s'arrête, on ne contourne pas
                    pages = {}; break
                pages.pop(q); continue
            except Exception as e:
                print(q, e); continue
            for d in r["results"]:
                t = " ".join([d.get("title") or "", *[x["name"] for x in d.get("tags") or []]])
                if "nd" not in d["license"].split("-"):
                    V[d["id"]] = {"texte": t[:600], "url": d["url"], "page": d["foreign_landing_url"], "auteur": d.get("creator") or d["id"], "licence": d["license"], "q": q}
            pages[q] += 1
            if pages[q] > min(r.get("page_count", 1), 12):
                pages.pop(q)
    ok = {k: v for k, v in V.items() if CHAT.search(v["texte"]) and MAL.search(v["texte"]) and not NON.search(v["texte"])}
    (D / "liste.json").write_text(json.dumps(ok, ensure_ascii=False, indent=0), encoding="utf-8"); print(n, "requêtes", len(V), "photos", len(ok), "légendes retenues", flush=True)
    telecharger(ok)


def catalogue():
    """Titres d'origine des 9 millions de photos Open Images (Flickr, CC BY 2.0), lus au fil de l'eau."""
    import csv, io
    ok, n = json.loads((D / "liste.json").read_text(encoding="utf-8")) if (D / "liste.json").exists() else {}, 0
    with u.urlopen("https://storage.googleapis.com/openimages/2018_04/image_ids_and_rotation.csv", timeout=60) as f:
        for r in csv.reader(io.TextIOWrapper(f, encoding="utf-8", errors="replace", newline="")):
            n += 1
            if len(r) > 10 and MAL.search(r[7]) and CHAT.search(r[7]) and not NON.search(r[7]):
                ok["cat_" + r[0]] = {"texte": r[7][:600], "url": r[10] or r[2], "url2": r[2], "page": r[3], "auteur": r[6], "licence": "by", "q": "openimages"}
    (D / "liste.json").write_text(json.dumps(ok, ensure_ascii=False, indent=0), encoding="utf-8"); print(n, "photos parcourues", len(ok), "légendes retenues", flush=True)
    telecharger(ok)


def telecharger(ok):
    (D / "images").mkdir(exist_ok=True)

    def tirer(a):
        f = D / "images" / f"{a[0]}.jpg"
        if f.exists():
            return 1
        for _ in range(3):
            try:
                b = u.urlopen(u.Request(a[1]["url"] if _ == 0 else a[1].get("url2", a[1]["url"]), headers={"User-Agent": "research-script/1.0"}), timeout=40).read()
                if b[:2] == b"\xff\xd8" and len(b) < 30e6:
                    f.write_bytes(b); return 1
                return 0
            except Exception:
                time.sleep(2)
        return 0
    with ThreadPoolExecutor(4) as ex:
        print("téléchargées", sum(ex.map(tirer, ok.items())))


def _une(k):
    from . import chats_plus as c
    c.D = D; return c._une(k)


def reperes():
    os.environ["FILS"] = "1"; from collections import Counter
    N = sorted(f.stem for f in (D / "images").glob("*.jpg"))
    with ProcessPoolExecutor(6) as ex:
        r = [x for x in ex.map(_une, N, chunksize=8) if x]
    ok = [x for x in r if not x[3]]; L = json.loads((D / "liste.json").read_text(encoding="utf-8"))
    np.savez_compressed(D / "reperes.npz", noms=[x[0] for x in ok], X=np.stack([x[1] for x in ok]), visages=np.stack([x[2] for x in ok]), auteurs=[L[x[0]]["auteur"] for x in ok])
    print(len(r), dict(Counter(x[3] or "retenue" for x in r)), "auteurs", len({L[x[0]]["auteur"] for x in ok}))


def controle():
    from sklearn.metrics import roc_auc_score as auc
    from .modele_final import charger, combiner, lineaire
    m = charger(); a = np.load(D / "reperes.npz"); b = np.load(RACINE / "data" / "chats_plus" / "reperes.npz")
    z, o = lineaire(a["X"], m), lineaire(b["X"], m); s = np.array([n.split("_")[0] for n in b["noms"]]); r = np.random.default_rng(0); O = {}
    f = lambda x, y: float(auc(np.r_[np.ones(len(x)), np.zeros(len(y))], np.r_[x, y])); A = a["auteurs"]; ua = np.unique(A); idx = [np.flatnonzero(A == k) for k in ua]
    al = lambda v: float(np.mean([combiner([x], m)["p_une"] >= m["seuil"] for x in v]))
    for n, k in {"toutes": s != "", "oi": s == "oi", "coco": s == "coco"}.items():
        v = o[k]; t = [f(z[np.concatenate([idx[i] for i in r.integers(len(ua), size=len(ua))])], r.choice(v, len(v))) for _ in range(500)]
        O[n] = {"auc": [f(z, v), *np.percentile(t, [2.5, 97.5]).tolist()], "alertes_malades": al(z), "alertes_ordinaires": al(v), "n": [len(z), len(v)]}
    (RACINE / "results" / "legendes.json").write_text(json.dumps(O, indent=1), encoding="utf-8"); print(json.dumps(O))


if __name__ == "__main__":
    D.mkdir(parents=True, exist_ok=True); globals()[sys.argv[1]]()

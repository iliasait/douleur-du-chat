"""Cherche dans YFCC100M (100 millions de photos Flickr, licences Creative Commons) les chats légendés malades, blessés ou opérés.
Le catalogue officiel (base SQLite de 65 Go) est lu par morceaux, sans être enregistré.   python -m src.yfcc [secondes]"""
import json, re, sys, time, urllib.parse as p, urllib.request as u
from concurrent.futures import ProcessPoolExecutor
from .legendes import CHAT, D, MAL, NON

URL, TAILLE, BLOC = "https://multimedia-commons.s3.amazonaws.com/tools/etc/yfcc100m_dataset.sql", 65644027904, 64 * 2**20
VITE = re.compile(rb"sick|injur|wound|hurt|pain|surger|post-?op|stitche|abscess|infect|fractur|amputat|broken|malad|bless|enferm|herid|krank|verletz|malat|ferit|cone.of|collar|recover", re.I)
CHATB = re.compile(rb"\b(?:cats?|kitt(?:y|ies|ens?)|feline|chats?|chatte|chaton|gat[oa]s?|gatt[oi]|katzen?|kater)\b", re.I)
FIN = re.compile(rb"(https?://www\.flickr\.com/photos/[^/]+/\d+/)(https?://farm\d+\.static\.?flickr\.com/[\w/]+\.(?:jpg|png|gif))[^\0]{0,80}?(https?://creativecommons\.org/licenses/([\w-]+)/)")


def morceau(k):
    a, V, vus = k * BLOC, {}, -1
    for essai in range(3):
        try:
            b = u.urlopen(u.Request(URL, headers={"Range": f"bytes={a}-{min(TAILLE, a + BLOC + 8192) - 1}"}), timeout=90).read(); break
        except Exception:
            time.sleep(2)
    else:
        return k, 0, {}
    for m in VITE.finditer(b):
        i = m.start()
        if i < vus or not CHATB.search(b, max(0, i - 80), i + 90):
            continue
        f = FIN.search(b, i, i + 6000)
        if not f:
            continue
        debut = b.rfind(b"creativecommons.org", max(0, i - 6000), i)        # fin de la fiche précédente
        t = b[max(debut + 60, i - 700, 0) if debut >= 0 else max(0, i - 700):f.start()]
        if b".staticflickr.com" in t or b"creativecommons.org" in t:
            continue
        t = p.unquote_plus(t.decode("utf-8", "ignore")); vus = f.end()
        proche = any(MAL.search(t, max(0, c.start() - 45), c.end() + 45) for c in CHAT.finditer(t))
        if proche and not NON.search(t) and b"nd" not in f[4].split(b"-") and f[2].endswith(b"jpg"):
            q = f[2].decode(); V["y_" + q.rsplit("/", 1)[1].split("_")[0]] = {"texte": t[-700:], "url": q, "page": f[1].decode(), "auteur": f[1].decode().split("/")[4], "licence": f[4].decode(), "q": "yfcc"}
    return k, len(b), V


if __name__ == "__main__":
    t = time.time(); T = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9; F = D / "yfcc.json"
    E = json.loads(F.read_text(encoding="utf-8")) if F.exists() else {"faits": [], "photos": {}}
    n = -(-TAILLE // BLOC); reste = [k for k in range(n) if k not in set(E["faits"])]; lu = 0
    with ProcessPoolExecutor(8) as ex:
        for i in range(0, len(reste), 32):
            if time.time() - t > T:
                break
            for k, o, V in ex.map(morceau, reste[i:i + 32]):
                lu += o; E["photos"].update(V)
                if o: E["faits"].append(k)
            F.write_text(json.dumps(E, ensure_ascii=False), encoding="utf-8")
            if (i // 32) % 4 == 0: print(f"{len(E['faits'])}/{n}", len(E["photos"]), "légendes", f"{lu/1e6/(time.time()-t):.0f} Mo/s", flush=True)
    print("fini", len(E["faits"]), "/", n, len(E["photos"]), f"{time.time()-t:.0f}s")

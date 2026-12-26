"""Applique le tri fait en lisant le texte seul (data/legendes/choix_texte.txt), puis télécharge.   python -m src.legendes_choix"""
import json, re
from .legendes import CHAT, D, MAL, telecharger


def cle(v):
    t = re.sub(r"<[^>]+>|\s+", " ", v["texte"]); b = (0, 60)
    for c in CHAT.finditer(t):
        m = MAL.search(t, max(0, c.start() - 45), c.end() + 45)
        if m:
            b = (min(m.start(), c.start()), max(m.end(), c.end())); break
    return v["auteur"], t[max(0, b[0] - 28):b[1] + 28].strip()[:50]


if __name__ == "__main__":
    V = json.loads((D / "toutes.json").read_text(encoding="utf-8")); K = list(V); i = {int(x) for x in (D / "choix_texte.txt").read_text().split()}
    bon = {cle(V[K[j]]) for j in i}; ok = {k: v for k, v in V.items() if cle(v) in bon}      # même auteur et même légende : même décision
    (D / "liste.json").write_text(json.dumps(ok, ensure_ascii=False, indent=0), encoding="utf-8")
    for f in (D / "images").glob("*.jpg"):
        if f.stem not in ok:
            f.unlink()
    print(len(ok), "légendes gardées,", len({v["auteur"] for v in ok.values()}), "auteurs"); telecharger(ok)

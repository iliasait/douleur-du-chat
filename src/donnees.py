"""Chargement de Finka et al. 2019 (CC BY 4.0) : 932 configurations de 48 repères, 29 chats."""
from __future__ import annotations
import re
from pathlib import Path
import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
FINKA = RACINE / "data" / "finka2019"
PREFIXE = "41598_2019_46330_"
# Une image porte la mention « txt » collée au numéro, deux n'ont pas de numéro de trame.
MOTIF = re.compile(r"^cat_(\d+)_video_([1-4])(?:\.(\d+))?(?:\s*\.?txt)?$")


def charger_finka(chemin: Path | None = None) -> tuple[np.ndarray, pd.DataFrame]:
    """Renvoie (X, meta) : X de forme (n, 48, 2) en pixels, y vers le bas."""
    chemin = chemin or FINKA / f"{PREFIXE}MOESM4_ESM.csv"
    points, lignes = [], []
    for brut in chemin.read_text(encoding="utf-8-sig").splitlines():
        brut = brut.strip().strip('"').strip()
        if not brut:
            continue
        nom, *valeurs = [v.strip() for v in brut.split(",")]
        m = MOTIF.match(nom)
        if m is None or len(valeurs) != 96:
            raise ValueError(f"Ligne inattendue : {nom!r} ({len(valeurs)} valeurs)")
        points.append(np.array(valeurs, dtype=float).reshape(48, 2))
        lignes.append({"image": nom, "chat": f"cat_{m[1]}", "temps": int(m[2])})
    return np.stack(points), pd.DataFrame(lignes)


def charger_scores() -> pd.DataFrame:
    """Scores par chat et par temps (S9) : moyennes PC3/PC6/PC7 publiées et score Botucatu (MCPS)."""
    s = pd.read_excel(FINKA / f"{PREFIXE}MOESM7_ESM.xlsx").dropna(how="all")
    s.columns = ["chat", "condition", "pc3", "pc6", "pc7", "botucatu"]
    s["temps"] = s["condition"].str.extract(r"(\d)").astype(int)
    return s


def coefficients_acp() -> np.ndarray:
    """Coefficients d'ACP publiés (S2), forme (96, k)."""
    d = pd.read_excel(FINKA / f"{PREFIXE}MOESM3_ESM.xlsx", sheet_name="Supplementary data S2", header=None)
    ligne = next(i for i in range(5) if any("PC1" in str(v) for v in d.iloc[i]))
    col = next(j for j in range(d.shape[1]) if str(d.iloc[ligne, j]).strip() == "PC1")
    return d.iloc[ligne + 1: ligne + 97, col:].astype(float).to_numpy()

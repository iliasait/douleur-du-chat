"""python -m src.telecharger : récupère les données et modèles officiels, avec contrôle SHA-256."""
import hashlib, shutil, tarfile, urllib.request, zipfile
from .donnees import RACINE

PMC = "https://pmc-oa-opendata.s3.amazonaws.com/PMC6614427.1/"
HF = "https://huggingface.co/hugocornellier/cat-face-landmarks/resolve/main/"
PET = "https://thor.robots.ox.ac.uk/pets/"
FICHIERS = {
    "data/finka2020/Data_Sheet_1.xlsx": ("https://pmc-oa-opendata.s3.amazonaws.com/PMC7793770.1/Data_Sheet_1.xlsx", "82ae31d90a2dc88600b9357543ae22f8e6801e468a85dbb57020c72cf62c14ba"),
    "data/fgs_manuel/manuel.pdf": ("https://pmc-oa-opendata.s3.amazonaws.com/PMC6911058.1/41598_2019_55693_MOESM1_ESM.pdf", "3f2aed7d133f339c76ae604439de77b9d41cf87f37c688a23f847a10a77f930d"),
    "data/finka2019/41598_2019_46330_MOESM1_ESM.pdf": (PMC + "41598_2019_46330_MOESM1_ESM.pdf", "1f04219abd0343efe8eae952cc582f1d7047f5fe0260b8679f4d6709d9829f86"),
    "data/finka2019/41598_2019_46330_MOESM3_ESM.xlsx": (PMC + "41598_2019_46330_MOESM3_ESM.xlsx", "92707406bb83a4a9caf2eadddfced5a434b31076bd78b9f6aa772a643ad86a66"),
    "data/finka2019/41598_2019_46330_MOESM4_ESM.csv": (PMC + "41598_2019_46330_MOESM4_ESM.csv", "3c6b08dc7124ebaab8b4c252766dd2ee47a5516ab21cca504b7c755341cccf77"),
    "data/finka2019/41598_2019_46330_MOESM5_ESM.csv": (PMC + "41598_2019_46330_MOESM5_ESM.csv", "abc73b4fc5da01e507ce0cdbfa499f98a99992f31943664acfc517fe7f899a0d"),
    "data/finka2019/41598_2019_46330_MOESM6_ESM.csv": (PMC + "41598_2019_46330_MOESM6_ESM.csv", "99ccf68578fe45bbf695d45239c75a71fd83aa0d10719f9a0b464e4cd646b255"),
    "data/finka2019/41598_2019_46330_MOESM7_ESM.xlsx": (PMC + "41598_2019_46330_MOESM7_ESM.xlsx", "2fe14aaf9da8493584891a7f835a3728f7abfec07f202e7a24a4b6a993a21f50"),
    "data/catflw/catflw.zip": ("https://www.kaggle.com/api/v1/datasets/download/georgemartvel/catflw", "d06ce1e2fa75b24e8675855c9a3c9113f33c970732714a72cec06c37c8e9a860"),
    "data/oxford_pet/annotations.tar.gz": (PET + "annotations.tar.gz", "52425fb6de5c424942b7626b428656fcbd798db970a937df61750c0f1d358e91"),
    "data/oxford_pet/images.tar.gz": (PET + "images.tar.gz", "67195c5e1c01f1ab5f9b6a5d22b8c27a580d896ece458917e61d459337fa318d"),
    "models/hf_landmarks/cat_face_landmarks_full.tflite": (HF + "cat_face_landmarks_full.tflite", "1a8b09c4b30a8211de89979244ab90e595935c27fdba1e64b433990f8a3a5b66"),
    "models/hf_landmarks/cat_face_localizer.tflite": (HF + "cat_face_localizer.tflite", "a9621320ba8ca39b706c82649737c3cb72ef10ba37200ee91e84346600bee0c7"),
}


def empreinte(f):
    with open(f, "rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def main():
    for rel, (url, sha) in FICHIERS.items():
        f = RACINE / rel
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True); print("téléchargement", rel)
            with urllib.request.urlopen(url) as r, open(f, "wb") as s:
                shutil.copyfileobj(r, s)
        if empreinte(f) != sha:
            raise SystemExit(f"Empreinte inattendue : {rel}. Fichier modifié à la source ou téléchargement incomplet.")
        print("ok", rel)
    d = RACINE / "data" / "catflw"
    if not (d / "CatFLW dataset").exists():
        zipfile.ZipFile(d / "catflw.zip").extractall(d)
    for n in ("images", "annotations"):
        d = RACINE / "data" / "oxford_pet"
        if not (d / n).exists():
            with tarfile.open(d / f"{n}.tar.gz") as t:
                t.extractall(d, filter="data")


if __name__ == "__main__":
    main()

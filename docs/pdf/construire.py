"""Ajoute les références et compile sous WSL.   python docs/pdf/construire.py -> docs/Douleur_du_chat_documentation.pdf"""
import subprocess, shutil, re
from pathlib import Path
D = Path(__file__).parent; T = D / "article.tex"
REFS = [
 ("Casiez G, Roussel N, Vogel D (2012). 1 € filter: a simple speed-based low-pass filter for noisy input in interactive systems.", "CHI 2012", "2527 à 2530", "10.1145/2207676.2208639"),
 ("Chen T, Guestrin C (2016). XGBoost: a scalable tree boosting system.", "KDD 2016", "785 à 794", "10.1145/2939672.2939785"),
 ("Evangelista MC, Watanabe R, Leung VSY, Monteiro BP, O’Toole E, Pang DSJ, Steagall PV (2019). Facial expressions of pain in cats: the development and validation of a Feline Grimace Scale.", "Scientific Reports", "9:19128", "10.1038/s41598-019-55693-8"),
 ("Feighelstein M, Shimshoni I, Finka LR, Luna SPL, Mills DS, Zamansky A (2022). Automated recognition of pain in cats.", "Scientific Reports", "12:9575", "10.1038/s41598-022-13348-1"),
 ("Feighelstein M, Henze L, Meller S, et al. (2023). Explainable automated pain recognition in cats.", "Scientific Reports", "13:8973", "10.1038/s41598-023-35846-6"),
 ("Finka LR, Luna SP, Brondani JT, Tzimiropoulos Y, McDonagh J, Farnworth MJ, Ruta M, Mills DS (2019). Geometric morphometrics for the study of facial expressions in non-human animals, using the domestic cat as an exemplar.", "Scientific Reports", "9:9883", "10.1038/s41598-019-46330-5"),
 ("Finka LR, Luna SPL, Mills DS, Farnworth MJ (2020). The application of geometric morphometrics to explore potential impacts of anthropocentric selection on animals’ ability to communicate via the face: the domestic cat as a case study.", "Frontiers in Veterinary Science", "7:606848", "10.3389/fvets.2020.606848"),
 ("Kartynnik Y, Ablavatski A, Grishchenko I, Grundmann M (2019). Real-time facial surface geometry from monocular video on mobile GPUs.", "arXiv", "1907.06724", "10.48550/arXiv.1907.06724"),
 ("Martvel G, Farhat N, Shimshoni I, Zamansky A (2023). CatFLW: Cat Facial Landmarks in the Wild dataset.", "arXiv", "2305.04232", "10.48550/arXiv.2305.04232"),
 ("Martvel G, Lazebnik T, Feighelstein M, et al. (2024). Automated video-based pain recognition in cats using facial landmarks.", "Scientific Reports", "14:28006", "10.1038/s41598-024-78406-2"),
 ("Parkhi OM, Vedaldi A, Zisserman A, Jawahar CV (2012). Cats and dogs.", "CVPR 2012", "3498 à 3505", "10.1109/CVPR.2012.6248092"),
 ("Steagall PV, Monteiro BP, Marangoni S, Moussa M, Sautié M (2023). Fully automated deep learning models with smartphone applicability for prediction of pain using the Feline Grimace Scale.", "Scientific Reports", "13:21584", "10.1038/s41598-023-49031-2"),
 ("Steagall PV, Li J, Marangoni S, Bukhari SSUH (2026). Automated acute pain assessment in brachycephalic cats with ocular pain using the Feline Grimace Scale.", "Journal of the American Veterinary Medical Association", "264. Résumé consulté", "10.2460/javma.26.04.0301"),
 ("Thomee B, Shamma DA, Friedland G, et al. (2016). YFCC100M: the new data in multimedia research.", "Communications of the ACM", "59(2):64 à 73", "10.1145/2812802")]
L = ["%s \\textit{%s} %s. \\href{https://doi.org/%s}{doi:\\nolinkurl{%s}}" % (a.replace("€", "\\texteuro{}"), b, c, d, d) for a, b, c, d in REFS]
L += ["Autres ressources : détecteur de repères, \\url{https://huggingface.co/hugocornellier/cat-face-landmarks} (CC BY-NC 4.0) ; LiteRT.js, \\url{https://developers.google.com/edge/litert/web} (Apache 2.0) ; Open Images, \\url{https://storage.googleapis.com/openimages/web/index.html} ; COCO, \\url{https://cocodataset.org} ; Openverse, \\url{https://openverse.org}."]
L[7] = "\\newpage\\everypar{\\hangindent=1em}" + L[7]; L[-1] = L[-1].replace(" ; ", "~; ")      # équilibre les deux colonnes de la dernière page
(D / "sortie.tex").write_text(T.read_text(encoding="utf-8").replace("%REFS%", "\\par\n".join(L)), encoding="utf-8")
w = "/mnt/" + str(D.resolve()).replace("\\", "/").replace(":", "").replace("C", "c", 1)
r = subprocess.run(["wsl", "-e", "bash", "-lc", f"cd '{w}' && for i in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error sortie.tex >/dev/null || break; done; cat sortie.log"], capture_output=True).stdout.decode("utf-8", "replace")
print("\n".join(l for l in r.splitlines() if re.match(r"!|l\.\d|.*undefined|Overfull.*\((?:[5-9]|\d\d)|Output written", l)))
if (D / "sortie.pdf").exists() and "!" not in [l[:1] for l in r.splitlines()]: shutil.copy(D / "sortie.pdf", D.parent / "Douleur_du_chat_documentation.pdf")
for e in ("aux", "log", "out", "tex", "pdf"): (D / f"sortie.{e}").unlink(missing_ok=True)

# Repérer la douleur du chat sur son visage

Prototype qui place 48 repères sur le visage d'un chat, en photo ou en direct avec la caméra, et répond « signes possibles », « pas de signe » ou « je ne sais pas ».

**Aide au repérage, pas un diagnostic.** Usage non commercial.

![Accueil, scan en direct et résultat](docs/pdf/fig/application.jpg)

*Photo : Abyssinian_141, [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.fr), modifiée. L'état de santé de ce chat est inconnu.*

## Résultats

Mesurés sur 25 chattes suivies avant et après stérilisation, chaque chatte étant testée par un modèle qui ne l'a jamais vue.

| | 1 photo | 5 photos |
|---|---|---|
| Exactitude équilibrée quand l'outil répond (hasard : 50 %) | 70 % [65 ; 74] | **80 % [74 ; 86]** |
| Séances avec une réponse | 86 % | 84 % |
| Séances douloureuses classées « pas de signe » | 28 % | 15 % |

Ces chiffres sont probablement optimistes : une race, un sexe, une cause de douleur, et des réglages choisis sur ces mêmes chattes. La précision du scan vidéo n'a pas été mesurée. Sur une seule photo de chat ordinaire, l'outil signale une douleur dans 32 % des cas.

## Ce qui est repris, ce qui est fait ici

- **Repris** : le détecteur du visage et des 48 repères, le moteur LiteRT.js, les données publiques ([licences](LICENCES.md)).
- **Fait ici** : le modèle de douleur, la correction des repères et des races, la réponse « je ne sais pas », l'évaluation chat par chat, l'application et le scan.

## Documentation

- **[Documentation en PDF](docs/Douleur_du_chat_documentation.pdf)**, 6 pages
- [Rapport technique](docs/RAPPORT.md) · [Données et modèles](docs/REVUE.md) · [Protocole](docs/PROTOCOLE.md) · [Application et scan](docs/TECHNIQUE.md) · [Pistes](docs/PISTES.md)

## Installer et lancer (Python 3.12, PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m src.telecharger            # environ 2,3 Go, empreintes vérifiées
.venv\Scripts\python -m uvicorn web.app:app --port 8765
```

Puis ouvrir http://localhost:8765. Les photos sont traitées en mémoire et restent sur l'ordinateur.

Depuis un téléphone sur le même Wi-Fi, la caméra exige une adresse https. Créer un certificat ([commande](docs/TECHNIQUE.md)), puis remplacer `ADRESSE_DU_PC` :

```powershell
.venv\Scripts\python -m uvicorn web.app:app --host ADRESSE_DU_PC --port 8766 --ssl-keyfile web/certificat/cle.pem --ssl-certfile web/certificat/cert.pem
```

Le navigateur affiche un avertissement, car le certificat est fait maison. Ne jamais partager `cle.pem`.

## Tout recalculer

```powershell
$env:OMP_NUM_THREADS = 1                            # évite la saturation du processeur
.venv\Scripts\python -m src.etiquettes             # retrouve les conditions cliniques
.venv\Scripts\python -m src.experience A principal # idem B-pre, B-zero, R1, R2
.venv\Scripts\python -m src.experience A principal aleatoire
.venv\Scripts\python -m src.experience A T2vT1     # idem A T2vT3, A T2vTous, R1 T2vT1
.venv\Scripts\python -m src.detecteur_eval
.venv\Scripts\python -m src.experience A2 principal
.venv\Scripts\python -m src.neutres detecteur      # erreur du détecteur par race
.venv\Scripts\python -m src.correction detecter    # repères détectés contre annotés (filtres de models/modele.json, fourni)
.venv\Scripts\python -m src.bout_en_bout A2 corrige # idem A2 brut, A corrige
.venv\Scripts\python -m src.usages                 # 1 ou 3 photos, avec ou sans référence
.venv\Scripts\python -m src.hypotheses             # 1 à 5 photos, « je ne sais pas »
.venv\Scripts\python -m src.modele_final
.venv\Scripts\python -m src.robustesse races       # idem perturbations
.venv\Scripts\python -m src.analyse                # results/metriques.json et figure
.venv\Scripts\python -m src.analyse_a2
.venv\Scripts\python -m src.signes                 # signes affichés
.venv\Scripts\python -m src.reference              # demande data/chats_plus (essais ci-dessous)
.venv\Scripts\python -m src.test_externe           # 12 chats du manuel FGS
.venv\Scripts\python -m pytest -q
```

## Refaire les essais de la section 7 du rapport

Avec `OMP_NUM_THREADS=1`. Compter environ 2 h et 4 Go de photos.

```
python -m src.chats_plus liste ; python -m src.chats_plus images ; python -m src.chats_plus reperes 9
python -m src.auto reserve
python -m src.yfcc ; python -m src.legendes_choix ; python -m src.legendes reperes ; python -m src.legendes controle
python -m src.bout_en_bout M2 corrige     # puis A3 et M4
python -m src.auto bilan ; python -m src.auto surentrainement A2 A R1 R2 M2 A3 M4
python -m src.nb_points
```

`legendes_choix` part aussi d'un tri manuel des légendes, `data/legendes/choix_texte.txt`, non publié car il reprend des textes d'auteurs. L'essai M4 n'est donc pas entièrement reproductible depuis ce dépôt.

Le PDF se recompile avec `python -m docs.pdf.figures` puis `python docs/pdf/construire.py` (pdflatex sous WSL).

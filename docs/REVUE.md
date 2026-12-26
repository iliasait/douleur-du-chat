# Revue des données et modèles publics (26/12/2026)

## Utilisés

| Ressource | Contenu | Licence | Rôle ici |
|---|---|---|---|
| [Finka et al. 2019](https://doi.org/10.1038/s41598-019-46330-5), suppléments S2, S6 et S9 ([copie officielle PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6614427/)) | 48 repères manuels sur 932 images de 29 chattes, avant et après stérilisation, score clinique par temps. **Pas les images.** | CC BY 4.0 | Seules étiquettes de douleur utilisées |
| [Finka et al. 2020](https://doi.org/10.3389/fvets.2020.606848), supplément | 48 repères manuels sur 1888 visages neutres, 19 races. Pas d'étiquette de douleur. | CC BY 4.0 | Variation normale entre chats, correction du détecteur, fausses alertes |
| Manuel de la FGS, [Evangelista et al. 2019](https://doi.org/10.1038/s41598-019-55693-8), annexe 1 | Photos de 12 chats, une note par photo | CC BY 4.0 | Test sur vraies photos uniquement |
| [CatFLW](https://www.kaggle.com/datasets/georgemartvel/catflw) ([article](https://arxiv.org/abs/2305.04232)) | 2079 photos, 48 repères | CC BY-NC 4.0 | Test du détecteur, préentraînement, filtre de plausibilité |
| [cat-face-landmarks](https://huggingface.co/hugocornellier/cat-face-landmarks) | Localisateur de visage et détecteur de 48 repères | CC BY-NC 4.0 (poids) | Réutilisé tel quel |
| [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) | Photos de 12 races de chats et 25 de chiens | CC BY-SA 4.0, droits des photos aux auteurs | Robustesse par race |
| [SSDLite320 COCO, torchvision](https://github.com/pytorch/vision) | Détection chat/chien | Code BSD ; licence propre des poids non précisée par le dépôt | Filtre « est-ce un chat ? » |

**Conséquence : l'ensemble est limité à un usage non commercial.**

[LiteRT.js 2.6.0](https://www.npmjs.com/package/@litertjs/core) (Google, Apache 2.0), copié dans `web/litert/`, fait tourner le modèle de repères dans le navigateur pour le scan.

## Utilisés pour les essais seulement (aucun n'entre dans l'outil)

| Source | Usage | Licence |
|---|---|---|
| [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) et [COCO 2017](https://cocodataset.org) | Chats ordinaires | Photos sous licences Creative Commons ou Flickr, propres à chaque image |
| [YFCC100M](https://multimediacommons.wordpress.com/yfcc100m-core-dataset/) et [Openverse](https://openverse.org) | Chats légendés « malade », « blessé », « opéré » | Creative Commons sans clause ND, souvent non commerciales ; auteur et licence conservés dans `data/legendes/liste.json` |
| [DINOv2-small](https://huggingface.co/facebook/dinov2-small) | Lecture de l'image entière | Apache 2.0 |

## Écartés

| Ressource | Motif |
|---|---|
| Images de [Feighelstein et al. 2022](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9187730/) | L'article les annonce publiques sur [GitLab](https://gitlab.com/is-annazam/automated-recognition-of-pain-in-cats) ; le dépôt renvoie 404. Une archive publique existe (464 images). J'en ai lu la liste et le fichier README : **aucune licence**. Images non téléchargées. |
| Données de [Steagall et al. 2023](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10703818/) | Non publiques, sur demande aux auteurs |
| Données d'[Evangelista et al. 2019](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6911058/) (FGS) | Sur demande aux auteurs |
| 84 chats de [Feighelstein et al. 2023](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10238514/) | Sur demande aux auteurs |
| [feline-pain-detection](https://github.com/ninthmoon19/feline-pain-detection), [Automated-assesment-of-acute-pain-in-cats](https://github.com/fabianatuliga/Automated-assesment-of-acute-pain-in-cats) | 130 et 158 annotations sur photos web, sans validation vétérinaire indiquée ni licence déclarée |
| Google Images, Flickr, Wikimedia Commons | Beaucoup de chats, y compris « blessés » ou « malades », mais personne n'y a évalué la douleur. Les étiqueter à l'œil fausserait l'apprentissage et la mesure. Les légendes des auteurs ont été essayées comme étiquettes faibles : sans gain (rapport, section 7). |
| DataCite, Figshare, Zenodo, Dryad, Dataverse, Borealis, suppléments de 10 articles sur la douleur féline | Scores sans images, ou données sur demande |
| Jeux « cat emotion » de Kaggle | Licence inconnue, pas d'étiquette de douleur établie |

## Reprendre un modèle ou en créer un ?

**Reprendre le détecteur de visage et de repères ; créer un petit classifieur de douleur.**

- *Reprendre le détecteur* : le modèle public tient ses promesses (erreur mesurée 3,51 %, annoncée 3,48 %). Le refaire n'apporterait rien ici.
- *Aucun classifieur de douleur validé n'est disponible* : je n'ai trouvé aucun poids public des trois articles de référence. Il faut donc l'entraîner.
- *Ne pas inventer un gros réseau* : avec 25 chats, le réseau neuronal fait au mieux jeu égal avec une régression logistique (AUC 0,683 contre 0,689). Le préentraîner sur 2079 visages n'aide pas de façon démontrable (différence -0,021 [-0,042 ; 0,006]).
- Le facteur limitant est le nombre de chats annotés, pas l'architecture.

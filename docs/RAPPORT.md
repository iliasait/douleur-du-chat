# Estimation de la douleur féline sur photo : rapport technique

26 décembre 2026, version 3 (même modèle que la version 2, avec 1 à 5 photos et la réponse « je ne sais pas »). Prototype de recherche, **pas un dispositif de diagnostic**.

## 1. En bref

- **Version en service : 80 % [74 ; 86] d'exactitude équilibrée avec 5 photos, sur les 84 % de cas où l'outil répond.** Sinon il dit « je ne sais pas » ; 16 % des séances douloureuses sont dans ce cas et 15 % sont classées « pas de signe » (section 7). Chiffre probablement optimiste. Les points suivants décrivent le même modèle obligé de répondre.
- **Exactitude équilibrée sur des chats jamais vus : 68 % [63 ; 72] avec une photo, 73 % [68 ; 79] avec trois** (hasard : 50 %). Mesure sur repères de clinique, avec les erreurs réelles du détecteur ajoutées.
- **Premier test sur vraies photos** : sur les 12 chats du manuel de la FGS, l'indice monte avec la note des auteurs (Spearman 0,62 ; p = 0,02).
- Le modèle déployé (A2) dépasse **ma réimplémentation** de Feighelstein 2022 (AUC +0,062 [0,029 ; 0,095]). Les chiffres publiés, eux, ne sont ni reproduits ni dépassés.
- **Beaucoup de fausses alertes** : 46 % des photos de chats ordinaires dépassent le seuil avec une seule photo.
- Le nombre de chats douloureux (25) est le premier frein. L'outil n'est pas prêt pour un usage réel.

## 2. Données

850 images de 25 chattes européennes à poil court ([Finka et al. 2019](https://doi.org/10.1038/s41598-019-46330-5)).
Douleur = 1 h après stérilisation, avant analgésie de secours (246 images). Non-douleur = avant chirurgie et après analgésie (417 images). Le quatrième temps (187 images) ne sert qu'à une analyse secondaire.

**Piège du jeu publié.** Les fichiers s'appellent `cat_i_video_j`, mais *j* n'est pas le temps clinique : l'ordre diffère d'un chat à l'autre. L'utiliser directement donnerait des étiquettes fausses. J'ai retrouvé la condition de chaque vidéo en comparant les composantes PC3, PC6 et PC7 recalculées à celles publiées par temps : corrélation supérieure à 0,9999, et la deuxième affectation possible est toujours au moins 7 fois plus éloignée. C'est une reconstruction ; une confirmation des auteurs reste souhaitable.

**Compléments ouverts.** 1888 visages jugés neutres, 19 races, mêmes repères ([Finka et al. 2020](https://doi.org/10.3389/fvets.2020.606848), CC BY 4.0), sans étiquette de douleur ; 12 chats photographiés dans le manuel de la FGS (CC BY 4.0), réservés au test.

**L'étiquette n'est pas un score FGS.** Je n'ai trouvé aucun jeu d'images public avec scores FGS complets. Le modèle apprend « 1 h après chirurgie », en s'appuyant sur les zones du visage de la FGS. La sédation résiduelle peut donc être confondue avec la douleur.

## 3. Méthode

Protocole initial figé avant entraînement, puis addenda datés : [PROTOCOLE.md](PROTOCOLE.md). Ressources : [REVUE.md](REVUE.md).

- **A2 (déployé)** : direction moyenne « douleur - non-douleur » chat par chat, corrigée des variations normales entre chats grâce aux visages neutres. Ajouté après avoir vu les résultats de A, donc **exploratoire**.
- **A** (principal du protocole initial) : repères alignés, ACP, régression logistique.
- **B** : réseau neuronal, de zéro ou préentraîné sur CatFLW. **R1** : modèle à repères de Feighelstein 2022, réimplémenté. **R2** : mesures géométriques et XGBoost, dans l'esprit de Steagall 2023.
- **Correction du détecteur** : il place les repères autrement que Finka. Une correction apprise sur 410 photos ramène l'erreur de 4,6 % à 3,2 % sur 445 autres, et le biais de 3,1 % à 0,3 %.

Un chat est exclu à chaque pli. Alignement, réglages, calibration et seuil sont appris sans lui. Intervalles à 95 % par bootstrap de chats.

## 4. Résultats

### Une image, repères manuels

| Modèle | AUC | Sensibilité | Spécificité | Brier |
|---|---|---|---|---|
| **A2** | 0,723 [0,666 ; 0,780] | 0,77 [0,71 ; 0,84] | 0,60 [0,50 ; 0,69] | 0,203 |
| A | 0,689 [0,625 ; 0,752] | 0,64 [0,52 ; 0,77] | 0,64 [0,54 ; 0,76] | 0,212 |
| B, de zéro | 0,683 [0,627 ; 0,746] | 0,56 [0,44 ; 0,67] | 0,72 [0,62 ; 0,81] | 0,214 |
| R2, XGBoost | 0,673 [0,621 ; 0,729] | 0,60 [0,49 ; 0,73] | 0,61 [0,49 ; 0,74] | 0,216 |
| B, préentraîné | 0,662 [0,602 ; 0,734] | 0,60 [0,48 ; 0,72] | 0,68 [0,57 ; 0,77] | 0,221 |
| R1, Feighelstein | 0,661 [0,609 ; 0,716] | 0,67 [0,56 ; 0,77] | 0,58 [0,47 ; 0,68] | 0,217 |

A2 - A : +0,034 [-0,002 ; 0,072], supériorité **non établie** ; avec les erreurs du détecteur : +0,047 [0,014 ; 0,078]. A2 : pente de calibration 0,90 [0,61 ; 1,35], ECE 0,04.

![Performances](../results/fig_performance.png)

### Usages comparés, erreurs du détecteur ajoutées

Douleur (1 h après chirurgie) contre les deux temps suivants, un chat exclu.

| Usage | Exactitude équilibrée | Sensibilité | Spécificité | AUC |
|---|---|---|---|---|
| 1 photo | 0,68 [0,63 ; 0,72] | 0,69 [0,60 ; 0,77] | 0,67 [0,59 ; 0,74] | 0,74 [0,67 ; 0,81] |
| **3 photos** | **0,73 [0,68 ; 0,79]** | 0,69 [0,57 ; 0,80] | 0,77 [0,68 ; 0,85] | 0,82 [0,75 ; 0,89] |
| 1 photo + référence du chat | 0,67 [0,63 ; 0,72] | 0,67 | 0,68 | 0,71 [0,65 ; 0,79] |
| 3 photos + référence | 0,68 [0,63 ; 0,73] | 0,69 | 0,67 | 0,73 [0,67 ; 0,81] |

- Gain de 3 photos : +5,3 points [1,4 ; 9,0]. C'est le meilleur de quatre usages, pas le candidat principal : **à confirmer sur de nouveaux chats**.
- La photo de référence, candidat principal et piste jugée prometteuse dans la version 1, **n'apporte rien** ici.

**Valeur prédictive positive** (formule de Bayes)

| Prévalence | 1 photo | 3 photos |
|---|---|---|
| 1 % | 2 % | 3 % |
| 5 % | 10 % | 14 % |
| 20 % | 34 % | 43 % |

**Plus de chats aiderait encore.** AUC selon le nombre de chats d'apprentissage : 0,67 (5), 0,69 (10), 0,72 (15), 0,73 (20). La courbe monte encore, mais ralentit.

### Vraies photos notées par les auteurs de la FGS

12 chats du manuel, jamais utilisés pour entraîner ni régler : Spearman 0,62 (p = 0,02, unilatéral), AUC 0,81 pour les notes 2 contre 0 (4 chats contre 4). L'échec principal est un chat gris noté 2 pour la position de sa tête par rapport aux épaules, que les repères du visage ne mesurent pas. Exemples choisis pour être typiques, note portant sur un seul critère : **indice encourageant, pas une validation**.

### Comparaison aux articles

| Référence | Publié | Ce que j'obtiens |
|---|---|---|
| Feighelstein 2022, repères | Exactitude moyenne par chat 0,72 ± 0,13 (26 chats) | Réimplémentation : 0,63 ± 0,16. **Non reproduit.** A2 : 0,67 ± 0,13 (25 chats, classes non équilibrées, donc comparaison indicative) |
| Feighelstein 2022, ResNet50 sur images | 0,74 ± 0,18 | Non testable : images sans licence |
| Steagall 2023 | Exactitude 95,5 %, AUC 0,97 | Non testable : données privées. L'article ne mentionne pas de regroupement par chat ; un effet de fuite est possible, sans que je puisse le démontrer. |

Avec un découpage aléatoire par image, le modèle A gagne 0,047 d'AUC [0,011 ; 0,087] sans être meilleur : c'est l'effet d'une fuite.

## 5. Robustesse

Je mesure la **stabilité** de la chaîne, pas sa justesse clinique par sous-groupe.

**Détecteur** (311 images CatFLW hors entraînement, erreur médiane en % de la distance entre les yeux) : 3,5 au total. Visage sombre 3,5, clair 3,4. Scène sombre 3,4, claire 3,5. Tête inclinée de plus de 45° : 4,5 (12 images). Mon recadrage en trois étapes réduit les échecs (erreur > 10 %) de 4,2 % à 1,6 %.

Par race, face à l'annotation de Finka 2020 (avant correction, 40 photos par race) : de 4,3 % (Abyssin) à **6,5 % (Persan)**.

**Races** (Oxford-IIIT Pet, 60 photos par race, état de santé inconnu, une photo)

| Race | Photos refusées | Au-dessus du seuil |
|---|---|---|
| Abyssin | 18 % | 22/49 (45 %) |
| Bengal | 27 % | 10/44 (23 %) |
| Birman | 10 % | 30/54 (56 %) |
| Bombay (noir) | 18 % | 16/49 (33 %) |
| British Shorthair | 18 % | 36/49 (73 %) |
| Mau égyptien | 33 % | 12/40 (30 %) |
| Maine Coon | 7 % | 30/56 (54 %) |
| **Persan** | 22 % | 40/47 (85 %) |
| Ragdoll | 18 % | 26/49 (53 %) |
| Bleu russe | 10 % | 15/54 (28 %) |
| Siamois | 12 % | 15/53 (28 %) |
| **Sphynx** | 53 % | 10/28 (36 %) |

Même avec des repères manuels, 42 % [39 ; 45] des visages neutres de Finka 2020 dépassent le seuil du protocole initial, contre 30 % des images non douloureuses de clinique ; Scottish Fold 84 %, Persan 70 %. Le problème vient donc de la morphologie, pas seulement du détecteur.

**Perturbations simulées** (72 photos ; corrélation avec la photo d'origine)

| Perturbation | Refus | Corrélation |
|---|---|---|
| Sombre (gamma 2) | 1 % | 0,95 |
| Très sombre (gamma 3,5) | 10 % | 0,83 |
| Surexposé (gamma 0,4) | 0 % | 0,96 |
| Ombre latérale | 0 % | 0,98 |
| Rotation 15° | 6 % | 0,88 |
| Rotation 30° | 28 % | 0,81 |
| Perspective 25 % | 1 % | 0,93 |
| Perspective 45 % | 8 % | 0,84 |
| Flou | 22 % | 0,74 |
| Bruit | 1 % | 0,87 |
| JPEG 15 | 12 % | 0,91 |

### Cas d'échec

1. **Fausses alertes hors clinique (le plus grave)** : 46 % des photos ordinaires. La version 1 avait le défaut inverse (1,4 %, donc risque de manquer la douleur), à cause du biais de repères corrigé depuis. L'interface réserve donc « signes marqués » aux indices plus hauts que 90 % des photos ordinaires.
2. **Persans et faces plates** : 85 % des Persans dépassent le seuil.
3. **Sphynx** : 47 % ne sont pas reconnus comme chats ; l'interface permet de forcer l'analyse.
4. **Douleur visible surtout dans la posture** : non mesurée.
5. **Chat qui dort, bâille ou se lèche** ; profil ou visage coupé, le plus souvent refusés.

La planche d’exemples n’est pas publiée, car les photos appartiennent à leurs auteurs.

## 6. Limites

- 25 chats, une race, un sexe, une seule cause de douleur. Douleur chronique, mâles, chatons, seniors, faces plates : aucune validation.
- A2, le mode 3 photos et les seuils ont été choisis après avoir vu des résultats sur ces mêmes 25 chats : les chiffres peuvent être un peu optimistes.
- Les erreurs du détecteur viennent de photos ordinaires ; elles peuvent différer en clinique.
- Le palier « signes marqués » est une convention, pas un seuil validé.

## 7. Essais pour monter en précision (26/12/2026)

Règles écrites avant les résultats dans [PROTOCOLE.md](PROTOCOLE.md) (addenda 6 à 10), sauf le test du nombre de points, ajouté en réponse à une question. Seule H6 est dans l'outil, avec une marge réduite de moitié.

### Apprendre sur plus de chats

Examen : les 25 chats à douleur connue, chat testé exclu, une photo, erreurs du détecteur ajoutées. Écart = AUC sur chats appris moins AUC sur chats jamais vus (5 groupes, repères manuels).

| Modèle | AUC | Différence contre A2 [IC 98,3 %] | Exactitude équilibrée | Écart appris / jamais vus |
|---|---|---|---|---|
| A2 (actuel) | 0,707 | | 66,6 % | 0,06 |
| A3 : A2 + variations de 10 993 chats ordinaires | 0,712 | +0,005 [-0,009 ; 0,020] | 66,3 % | 0,06 |
| M2 : trie lui-même ces chats, puis apprend sur son tri | 0,663 | -0,044 [-0,084 ; -0,006] | 62,6 % | 0,28 |
| M4 : apprend sur 77 chats légendés « malade », « blessé » ou « opéré » | 0,652 | -0,055 [-0,115 ; 0,008] | 59,4 % | 0,29 |

- Aucun ne remplace A2. M2 est démontré moins bon ; M2 et M4 surapprennent.
- Légendes : 100 millions de photos parcourues (YFCC100M), plus Open Images et Openverse ; 307 légendes gardées sur le texte seul, 222 photos encore en ligne, 77 visages utilisables de 58 auteurs.
- L'indice d'A2 distingue à peine ces 77 chats des chats ordinaires : AUC 0,567 [0,486 ; 0,643], compatible avec le hasard. Soit ces légendes ne disent pas la douleur (chat guéri, sous antidouleur), soit A2 se transpose mal aux photos d'internet. Ces données ne permettent pas de trancher.

### Image entière (exploratoire)

Un modèle DINOv2 qui imite le tri d'A2 à partir des pixels suit mieux la note des 12 photos du manuel FGS : Spearman 0,71 contre 0,62, AUC 1,00 contre 0,81 (4 chats contre 4). Effectif trop petit pour conclure ; non déployé.

### Nombre de points

AUC moyenne avec 6, 12, 24, 36, 42 et 48 repères : 0,646, 0,680, 0,725, 0,740, 0,741, 0,742. Le gain est presque nul après 36.

### Usage : plus de photos, droit de ne pas répondre

| Hypothèse | Exactitude équilibrée [IC 95 %] | Gain contre 3 photos [IC 99 %] | Réponses données |
|---|---|---|---|
| 3 photos (référence de cet essai) | 73,8 % [68,3 ; 79,1] | | 100 % |
| H1 : 5 photos | 76,1 % [70,6 ; 81,4] | +2,3 [-1,3 ; 6,6] | 100 % |
| H1 : toute la séance (8,8 photos en moyenne) | 77,7 % [71,0 ; 84,4] | +3,8 [-2,3 ; 10,3] | 100 % |
| H2 : effet de la tête tournée retiré | 71,9 % | -1,9 [-4,8 ; 0,7] | 100 % |
| H3 : deux modèles | 70,8 % | -3,0 [-7,8 ; 0,8] | 100 % |
| H4 : photos de face favorisées | 71,4 % | -2,4 [-7,4 ; 2,7] | 100 % |
| H5 : « je ne sais pas », 3 photos | 80,4 % [73,9 ; 85,6] | +6,6 [3,0 ; 9,6] | 72 % |
| **H6 : « je ne sais pas », 5 photos** | **84,5 % [77,3 ; 90,6]** (84,49) | +10,7 [5,2 ; 16,0] | 69 % |

- H5 et H6 ne rendent pas le modèle meilleur : elles écartent les cas difficiles. Le score n'est valable qu'avec son taux de réponse ; 31 % des chats douloureux restent sans réponse en H6.
- H6 a été choisie après avoir vu H1 et H5, sur les mêmes 25 chats : chiffre probablement optimiste, à confirmer sur de nouveaux chats.

### Version en service

Même procédure pour 1 à 5 photos (`src/hypotheses.py`, puis `src/modele_final.py` et `src/reference.py`). Réglages : médianes des 25 seuils et des 25 marges, marges ensuite réduites de moitié (`PART_MARGE`, addendum 12) pour que l'outil réponde plus souvent.

| Photos | Exactitude équilibrée quand il répond [IC 95 %] | Sensibilité | Spécificité | Réponses | Séances douloureuses : sans réponse / manquées | VPP à 1 / 5 / 20 % |
|---|---|---|---|---|---|---|
| 1 | 70 % [65 ; 74] | 0,67 | 0,73 | 86 % | 15 % / 28 % | 2 / 12 / 38 % |
| 2 | 74 % [69 ; 78] | 0,72 | 0,76 | 87 % | 12 % / 24 % | 3 / 14 / 43 % |
| 3 | 77 % [71 ; 82] | 0,74 | 0,80 | 85 % | 19 % / 21 % | 3 / 15 / 46 % |
| 4 | 78 % [71 ; 84] | 0,77 | 0,79 | 84 % | 16 % / 19 % | 4 / 16 / 48 % |
| 5 | 80 % [74 ; 86] | 0,82 | 0,79 | 84 % | 16 % / 15 % | 4 / 17 / 49 % |

Coût du choix, à 5 photos : marge entière 84 % avec 69 % de réponses et 9 % de douleurs manquées ; sans marge 76 %, 100 % et 23 %. Dans la zone d'incertitude entière, forcer une réponse donne 57 % [53 ; 62].

- « 5 photos » veut dire jusqu'à 5 : 15 des 75 séances en ont moins.
- Sur 572 photos de chats ordinaires, une à la fois : 32 % de signalements, 26 % de « je ne sais pas », 42 % de « pas de signe ». Avec 5 photos, ce n'est pas mesuré sur des chats ordinaires.
- Sur les 12 photos du manuel FGS, une par chat : chats notés 2 : 3 signalements, 0 « je ne sais pas », 1 « pas de signe » ; chats notés 0 : 0 signalements, 2 « je ne sais pas », 2 « pas de signe ». Effectif trop petit pour conclure.
- **Scan en direct** : 5 images de vidéo, espacées d'au moins 1 seconde, choisies sur la qualité seule (visage visible, de face, droit, net, éclairé), jamais sur le score de douleur. La précision n'a pas été mesurée dans ce mode ; ses limites de qualité sont des réglages pratiques.
- **Suivi du visage** : méthode de [MediaPipe Face Mesh](https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/face_mesh.md) (recadrage d'après l'image précédente, recherche seulement en cas de perte). Les repères sont posés dans le navigateur par [LiteRT.js](https://developers.google.com/edge/litert/web) sur la puce graphique, avec retour au serveur si elle manque. Le suivi sert à viser ; le résultat vient toujours des images analysées par le serveur.
- **Signes expliqués** : oreilles tournées vers les côtés (plus marquées en cas de douleur chez 96 % des 25 chats), yeux plus fermés (88 %), oreilles plus basses (80 %), comparés à 7 984 photos ordinaires (`src/signes.py`). Museau et moustaches ne montrent aucune différence mesurable avec ces repères. Ce ne sont pas des scores FGS et ils ont été choisis sur ces mêmes 25 chats.
- Une photo envoyée en double n'est comptée qu'une fois. Des photos quasi identiques n'apportent pas le gain mesuré.

### Correction selon la race (en service, choix facultatif)

Écart-type entre races du taux de signalement : 18 → 9 points, IC à 97,5 % de la baisse [1 ; 13], sur 519 photos de 11 races. Persan 79 → 45 %, mais bengal 16 → 36 %. Moyenne presque inchangée (33 → 31 %). Détail et autres pistes : [PISTES.md](PISTES.md).

## 8. Prochaines étapes

1. **Obtenir plus de chats** : demander les données aux auteurs (Feighelstein 2022 et 2023, Evangelista 2019, Steagall 2023) et faire confirmer la correspondance vidéo → temps par l'équipe de Finka.
2. **Étude clinique prospective** : photos au smartphone, plusieurs races et causes, au moins deux vétérinaires notant la FGS en aveugle, consentement et avis éthique. Pour une sensibilité de 80 % connue à ± 10 points : environ 62 chats douloureux indépendants.
3. **Confirmer le mode 5 photos avec « je ne sais pas »** et fixer un seuil par morphologie sur ces nouveaux chats.
4. Entraîner l'approche sur l'image avec de vraies étiquettes de douleur, puis valider dans une autre clinique.

## Sources

- FGS : [Evangelista et al. 2019](https://doi.org/10.1038/s41598-019-55693-8). Seuil 0,39 ; sensibilité 90,7 %, spécificité 86,6 % pour des évaluateurs humains.
- [Feighelstein et al. 2022](https://doi.org/10.1038/s41598-022-13348-1) ; [Feighelstein et al. 2023](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10238514/)
- [Steagall et al. 2023](https://doi.org/10.1038/s41598-023-49031-2)
- [Finka et al. 2019](https://doi.org/10.1038/s41598-019-46330-5) ; [Finka et al. 2020](https://doi.org/10.3389/fvets.2020.606848) ; [CatFLW](https://arxiv.org/abs/2305.04232) ; [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/)
- Détecteur : [poids](https://huggingface.co/hugocornellier/cat-face-landmarks) et [code](https://github.com/hugocornellier/cat-face-landmarks-training)
- Essais de la section 7 : [Open Images V7](https://storage.googleapis.com/openimages/web/index.html), [COCO](https://cocodataset.org), [YFCC100M](https://multimediacommons.wordpress.com/yfcc100m-core-dataset/), [Openverse](https://openverse.org), [DINOv2](https://huggingface.co/facebook/dinov2-small)

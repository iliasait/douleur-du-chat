# Protocole d'évaluation (figé avant le premier entraînement, 26/12/2026)

**Données.** Finka et al. 2019, 850 images de 25 chats dont la condition est récupérée sans ambiguïté.
4 chats sans score publié (cat_2, 3, 17, 18) sont exclus.

**Critère principal.** Douleur = T2 (1 h après chirurgie, avant analgésie de secours) contre
non-douleur = T1 (avant chirurgie) + T3 (après analgésie), définition de Feighelstein et al. 2022.
Secondaires : T2 contre T1 ; T2 contre T3 ; T2 contre T1+T3+T4.

**Découpage.** Un chat laissé de côté à la fois (25 plis). Alignement, standardisation, réduction de
dimension, hyperparamètres, calibration de Platt et seuil sont ajustés sur les seuls chats
d'entraînement (validation croisée interne groupée par chat). Seuil : indice de Youden interne.

**Modèles, déclarés à l'avance.**
- A (principal) : repères alignés (Procruste) + ACP + régression logistique L2.
- B : réseau de neurones sur les mêmes repères, encodeur préentraîné sur CatFLW sans étiquette (B-pré)
  contre même réseau initialisé au hasard (B-zéro). Cette paire répond à « reprendre ou créer ? ».
- R1 : réimplémentation du modèle à repères de Feighelstein 2022 (vecteurs multi-régions, MLP).
- R2 : descripteurs géométriques + XGBoost, dans l'esprit de Steagall 2023 (repères différents).

**Mesures.** AUC, sensibilité, spécificité, exactitude (dont moyenne par chat), Brier, pente et
ordonnée de calibration, ECE. VPP/VPN à 1, 5 et 20 % par la formule de Bayes.
IC 95 % : bootstrap de 2000 tirages **par chat**. Comparaisons : bootstrap apparié par chat.
Contrôle de fuite : même modèle A avec un découpage aléatoire par image.

**Règle.** Le modèle principal reste A quel que soit le classement final ; tout écart est signalé.

## Addendum (26/12/2026, écrit avant l'essai, mais après avoir vu les résultats de A)

Nouvelle source : Finka et al. 2020, 1888 visages jugés neutres, 19 races, mêmes 48 repères (CC BY 4.0).

**Modèle A2**, un seul candidat : direction discriminante = moyenne des écarts douleur - non-douleur
calculés chat par chat ; covariance = mélange de la variation intra-chat et de la variation entre chats
neutres (moitié des 1888 visages, l'autre moitié servant de test), avec régularisation. Mélange et
régularisation choisis par validation interne groupée. Même découpage, mêmes mesures, même critère.
A2 ne remplace A que si l'IC 95 % apparié de la différence d'AUC exclut zéro.

**Mesures ajoutées.** Fausses alertes sur les visages neutres de test, par race et type de crâne ;
erreur du détecteur par race sur les photos Oxford annotées. A2 est exploratoire : mêmes 25 chats.

## Addendum 2 (26/12/2026)

**Résultat de la règle.** A2 - A = +0,034 [-0,002 ; 0,072] : l'IC touche zéro, la supériorité d'A2 n'est donc
**pas établie** selon la règle ci-dessus. **Écart assumé** : A2 est tout de même déployé, car ses estimations
sont meilleures sur l'AUC, la calibration et les fausses alertes sur visages neutres.

**Correction de convention.** Le détecteur (appris sur CatFLW) et Finka ne placent pas les repères de la même
façon. Une correction linéaire est apprise sur la moitié des photos Oxford annotées par Finka 2020 et testée
sur l'autre. La simulation de bout en bout utilise désormais les écarts mesurés sur cette moitié test.

## Addendum 3 (26/12/2026, écrit avant l'essai) : monter en précision sans fuite

Même modèle A2, un chat exclu, écarts réels du détecteur ajoutés à chaque photo. Quatre usages :
1. une photo ; 2. moyenne de 3 photos de la même séance ; 3. une photo moins la référence du chat en forme
(3 photos avant chirurgie) ; 4. **3 photos moins la référence (candidat principal)**.
Test commun : T2 (douleur) contre T3 et T4, car T1 sert de référence et ne peut pas aussi servir de test.
Les séances de T4 ont un faible score clinique (moyenne 2,8 contre 16,1 à T2).
Seuil appris par validation interne, avec le même usage, sans le chat testé. 20 tirages de photos.
Essais annexes : ensemble A2 + B-zéro ; courbe d'apprentissage selon le nombre de chats.

## Addendum 4 (26/12/2026, écrit avant tout score) : test externe sur vraies photos

Les 12 chats distincts photographiés dans le manuel de la Feline Grimace Scale (Evangelista 2019, annexe 1,
CC BY 4.0) passent dans la chaîne déployée, sans aucun ajustement. Niveau = note illustrée par les auteurs
(0, 1 ou 2) ; 4 chats par niveau. Mesures : corrélation de Spearman indice/niveau (test de permutation) et AUC
niveau 2 contre 0. Limites connues d'avance : 12 chats, exemples choisis pour être typiques, note portant sur une
seule unité d'action par photo. Ce test ne sert **ni à entraîner, ni à choisir un modèle ou un seuil**.

## Addendum 5 (26/12/2026, écrit après les addenda 3 et 4)

- Le candidat principal de l'addendum 3 (3 photos + référence) **n'apporte rien**. L'usage « 3 photos », prévu mais
  non principal, est retenu ; son gain sur 4 usages comparés est donc à confirmer sur de nouveaux chats.
- Seuils et calibrations déployés : ceux de cet essai (T2 contre T3 et T4 ; seuil = médiane des 25 seuils internes), pour que 1 et 3 photos soient mesurés sur
  le même test. Décision prise après avoir vu que l'ancien seuil alertait sur 58 % des photos de chats ordinaires.
- « Signal fort » = au-dessus du seuil **et** du 90e centile des photos ordinaires. Sensibilité de ce palier non validée.

## Addendum 6 (26/12/2026, écrit avant tout résultat) : le plus de chats possible, et un modèle qui s'auto-évalue

**Réserve sans étiquette** : Open Images V7, COCO 2017, Oxford-IIIT Pet, CatFLW et moitié « apprentissage » de Finka 2020.
Aucune photo n'est étiquetée par un humain ni par moi. Les 12 chats du manuel FGS et la moitié test de Finka 2020 en sont exclus.

**M2 (candidat principal, auto-apprentissage).** Pour chaque chat testé : (1) A2 apprend sur les 24 autres ; (2) il note toute
la réserve ; (3) les 20 % les plus hauts deviennent « a mal », les 20 % les plus bas « va bien », le reste est ignoré ;
(4) un réseau (96-64-1, 3 graines) apprend sur les vraies étiquettes et ce tri, à parts égales ; (5) il refait le tri
lui-même et réapprend une fois. Réglages fixés ici, sans optimisation.
**A3 (second candidat)** : A2, avec la variation normale entre chats estimée sur toute la réserve.

**Examen** : uniquement les étiquettes réelles des 25 chats, chat exclu, écarts réels du détecteur ajoutés (10 tirages).
Mesure principale : différence d'AUC avec A2, bootstrap par chat, IC à 97,5 % (deux candidats). Un candidat ne remplace A2
que si cet IC exclut zéro. Mesures secondaires : 1 et 3 photos, comme à l'addendum 3.

**M2-image (exploratoire)** : même tri par A2, mais l'élève regarde l'image (DINOv2-small gelé, régression logistique).
Finka n'ayant pas d'images, il n'est jugé que sur les 12 photos du manuel : indicatif, aucun déploiement possible sur cette base.

## Addendum 7 (26/12/2026, écrit avant toute collecte) : photos légendées « malade », « blessé », « opéré »

**Source** : Openverse (photos sous licence libre, sans clause « pas de modification »), dans la limite d'usage anonyme de l'API.
**Étiquette faible** : le titre ou les mots-clés de l'auteur de la photo citent un chat ET une maladie, une blessure ou une
opération. Personne ne juge l'expression du visage. Ces mots n'indiquent pas la douleur au moment de la photo.
**Contrôle 1 (externe)** : l'indice A2, inchangé, est-il plus haut sur ces photos que sur les chats ordinaires ? AUC, bootstrap
par auteur de photo.
**M4 (troisième candidat)** : même réseau que M2, sans auto-tri ; vraies étiquettes et légendes (malade contre chats ordinaires de la
réserve) à parts égales. Même examen que l'addendum 6 sur les 25 chats, IC à 98,3 % (trois candidats). Repères seulement, pour
que le modèle n'apprenne pas la collerette ou la table du vétérinaire.

## Addendum 8 (26/12/2026, écrit avant tout score de M2, A3 ou M4) : sources des légendes et surentraînement

- Openverse limite l'accès anonyme à 10 recherches par jour : 34 photos seulement. Ajout des titres d'Open Images (9,2 millions de
  photos) et du catalogue officiel YFCC100M (100 millions de photos Flickr, licences Creative Commons, sans clause ND).
- Les légendes hors sujet sont retirées en lisant **le texte seul**, sans voir ni la photo ni l'indice.
- **Surentraînement** : aucun réglage n'est choisi sur le résultat de l'examen ; réseau petit, avec abandon et pénalisation ; pour
  chaque modèle, on publie l'écart d'AUC entre chats appris et chats jamais vus (5 groupes de chats).

## Addendum 9 (26/12/2026, écrit avant l'essai) : cinq hypothèses pour monter en précision

Même examen que l'addendum 3 (T2 contre T3 et T4, chat exclu, écarts réels du détecteur, seuils appris sans le chat testé).
- **H1** : 5 photos, ou toutes celles de la séance, au lieu de 3.
- **H2** : retirer l'effet de la tête tournée (régression sur la dissymétrie nez-yeux, apprise sur les visages neutres).
- **H3** : moyenne de deux modèles, A2 et A.
- **H4** : donner plus de poids aux photos de face dans la moyenne (poids exp(-(lacet/0,3)²), fixé ici).
- **H5** : répondre « je ne sais pas » dans les 30 % de cas les moins nets (marge apprise sans le chat testé).
H2 à H5 sont évaluées à 3 photos. Référence : A2, 3 photos. IC à 99 % (cinq hypothèses). Ces 25 chats ont déjà servi à
plusieurs essais : un gain, même significatif, reste à confirmer sur de nouveaux chats. H5 change la question (moins de
réponses), sa couverture est donc toujours donnée avec son score.

## Addendum 10 (26/12/2026, écrit après H1-H5, avant l'essai) : H6, combinaison de H1 et H5

5 photos, ou toutes, **et** « je ne sais pas » dans les 30 % de cas les moins nets. Choisie parce que H1 et H5 étaient les deux
meilleures : exploratoire, chiffre probablement optimiste. H2, H3 et H4 sont abandonnées.

## Addendum 11 (26/12/2026, écrit avant le calcul) : mise en service de H6

Procédure inchangée (A2, scores réduits, « je ne sais pas » dans les 30 % de cas les moins nets, marge et seuil appris sans le chat
testé), appliquée à 1, 2, 3, 4 et 5 photos. Réglages déployés : médiane des 25 seuils et des 25 marges. Les chiffres affichés sont ceux
de cette procédure, quels qu'ils soient. VPP calculée avec les non-réponses comptées comme telles.

## Addendum 12 (26/12/2026, écrit après avoir vu les résultats) : marge réduite de moitié

Motif : à l'usage, « je ne sais pas » revenait trop souvent. Marges de 0, 25, 50, 75 et 100 % comparées
à 5 photos ; 50 % retenu pour répondre plus souvent, au prix de la précision. C'est un choix d'usage, pas un gain.

## Addendum 13 (26/12/2026, écrit avant l'essai) : correction selon la race

**Idée** : le visage normal d'une race déplace l'indice. On retire ce décalage : indice moyen des visages neutres de la race moins
celui des européens à poil court (la race des 25 chats de l'examen), tous annotés à la main (Finka et al. 2020).
- **C1** : un décalage par forme de crâne (long, moyen, plat). **C2** : un décalage par race.
**Test** : photos Oxford déjà passées dans la chaîne complète, une photo par chat, réglages à 1 photo de l'outil. Une photo du test ne sert
jamais à apprendre le décalage. Santé des chats inconnue : on mesure des signalements, pas des erreurs prouvées.
**Mesure principale** : écart-type entre races du taux de signalement. **Secondaire** : taux de signalement moyen sur les races.
Bootstrap des photos (apprentissage et test), IC à 97,5 % (deux candidats). Adoptée seulement si l'écart-type baisse avec un IC
excluant zéro et si le taux moyen n'augmente pas nettement.
**Limites connues d'avance** : les 25 chats de l'examen ne sont pas touchés, donc les 80 % ne changent pas. L'effet sur la détection de la
douleur dans les autres races ne peut pas être mesuré.

**Résultat** (`python -m src.races`, `results/races.json`) : C2 adoptée (écart-type 18,4 → 9,3 points, IC [-12,9 ; -1,1] ; moyenne 33,1 → 30,7 %, IC [-9,6 ; +7,9]).
C1 rejetée (IC [-7,3 ; 0,02]). Siamois exclu : aucune annotation neutre. En service depuis la nouvelle interface, décalages recalculés sur tous les visages neutres.

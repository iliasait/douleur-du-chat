# Pistes d'amélioration, classées

26 décembre 2026. Point de départ : 80 % [74 ; 86] avec 5 photos quand l'outil répond (84 % des cas), mesuré sur 25 chattes en clinique.

## 1. Corriger selon la race : en service

**Problème.** L'outil a appris sur des européens à poil court. Un visage normal de persan lui paraît douloureux.
**Méthode.** On retire de l'indice le décalage moyen des visages neutres de la race (1 590 photos, 18 races en plus de l'européen). Règles écrites avant l'essai : [PROTOCOLE.md](PROTOCOLE.md), addendum 13. Test sur 519 autres photos de 11 races, analysées une à une. Certaines peuvent montrer le même chat.

| Signalements sur une photo ordinaire | Actuel | Corrigé par race |
|---|---|---|
| Persan | 79 % | 45 % |
| British Shorthair | 49 % | 33 % |
| Ragdoll | 35 % | 29 % |
| Maine Coon | 27 % | 16 % |
| Birman | 44 % | 44 % |
| Bleu russe | 26 % | 26 % |
| Bombay | 24 % | 27 % |
| Abyssin | 24 % | 33 % |
| Sphynx | 25 % | 32 % |
| Mau égyptien | 15 % | 18 % |
| Bengal | 16 % | 36 % |
| **Écart-type entre races** | **18 points** | **9 points** |
| **Moyenne des races** | 33 % | 31 % |

- L'écart-type baisse de 9 points, IC à 97,5 % [-13 ; -1] : critère d'adoption atteint. Corriger selon la seule forme du crâne ne suffit pas (IC [-7 ; 0]).
- La correction rend l'outil **plus équitable entre races** ; elle ne réduit presque pas les alertes en moyenne, et elle les augmente chez le bengal.
- Elle ne change pas les 80 %, et son effet sur la détection de la douleur dans ces races n'est pas mesurable avec les données actuelles.
- Siamois : pas de visages neutres annotés, donc pas de correction.
**Dans l'outil.** Un choix facultatif « Race », et un avertissement en plus pour le persan, même après correction.

## 2. Obtenir de vraies données : le plus gros potentiel

| Équipe | Données | Ce que ça permettrait |
|---|---|---|
| Steagall et al. 2023 | 3 447 photos notées sur la FGS | Apprendre la vraie échelle, et non « 1 h après chirurgie » |
| Martvel et al. 2024 | Vidéos de deux groupes, dont 54 vidéos de 27 chattes | Tester la vidéo, vérifier sur d'autres causes de douleur |
| Finka et al. 2019 | Correspondance vidéo → moment clinique | Confirmer les étiquettes que j'ai reconstruites |

Les articles de Steagall et de Martvel indiquent un accès sur demande raisonnable. Une réponse n'est pas garantie. La demande est faite. Dès réception, le premier usage serait de **tester l'outil actuel sans le modifier** : ce serait sa première vraie vérification hors des 25 chats.

## 3. Scanner plus de 5 images : petit gain, facile

En répondant toujours : 76,1 % à 5 photos, 77,7 % avec toute la séance (8,8 en moyenne). Écart non démontré. Des images de vidéo proches se ressemblent, donc le gain serait sans doute plus faible en scan. À reprendre si la piste 2 aboutit.

## 4. Analyser le mouvement : à attendre

[Martvel et al. 2024](https://doi.org/10.1038/s41598-024-78406-2) annonce plus de 70 % et 66 % sur deux groupes et conclut que le mouvement compte. Je n'ai pas de vidéos étiquetées : rien à apprendre ni à vérifier pour l'instant. Ces chiffres ne se comparent pas directement aux 80 %, car l'outil peut dire « je ne sais pas ».

## 5. Regarder l'image entière : à attendre

Un modèle DINOv2 suivait mieux la note sur 12 photos du manuel FGS (Spearman 0,71 contre 0,62). C'est trop peu pour conclure. À relancer avec les photos de la piste 2.

## Écartées après essai

Photo de référence du chat en forme, plus de 48 repères, auto-apprentissage sur 10 993 chats, photos légendées « malade », moyenne de deux modèles, correction de la tête tournée. Résultats dans le [rapport](RAPPORT.md), sections 4 et 7.

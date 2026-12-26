# Documentation technique : application et scan en direct

26 décembre 2026. La méthode du modèle et ses résultats sont dans le [rapport](RAPPORT.md), les sources et licences dans la [revue](REVUE.md).

## Vue d'ensemble

```
Téléphone (navigateur)                          PC (FastAPI, web/app.py)
caméra -> suivi des 48 repères sur le GPU  <--  modèle et moteur, au chargement
       -> petite image, en continu         -->  /api/cadrer   : qualité seule, aucun score
       -> 5 images retenues                -->  /api/analyser : score, réponse, signes
```

Les images sont traitées en mémoire et ne sont pas enregistrées. Rien ne sort du réseau local.

## Scan en direct (`web/index.html`)

1. **Recherche.** L'image entière (560 px) part vers `/api/cadrer` : détecteur de chat COCO, puis visage, puis 48 repères.
2. **Suivi.** Chaque image est recadrée d'après les repères de la précédente, avec 22 % de marge. Seul le modèle de repères tourne, à la cadence de la caméra si le téléphone suit. C'est la méthode de [MediaPipe Face Mesh](https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/face_mesh.md).
3. **Affichage.** L'image analysée est affichée en même temps que ses propres repères, reliés par des lignes : les points ne peuvent pas être en retard sur le visage. C'est le principe des démos de suivi de la main. Chaque point est lissé selon son déplacement, fort quand il tremble, nul quand il bouge. Sans WebGPU, les points sont dessinés par-dessus la vidéo et prolongés sur leur lancée (200 ms au plus).
4. **Contrôle.** En parallèle, le serveur juge un recadrage du visage. Après 3 refus de suite pour repères non plausibles, retour à la recherche.
5. **Sélection.** Une image pleine résolution est gardée si le serveur ne signale aucun défaut, avec au moins 1 seconde d'écart. À 5 images, `/api/analyser` donne le résultat. L'utilisateur voit une barre continue, pas des photos : garder 5 images espacées conserve le mode dont la fiabilité a été mesurée. Faire la moyenne de toutes les images du scan serait un autre usage, non mesuré.

La sélection ne voit jamais le score de douleur : choisir les images d'après lui fausserait le résultat.

### Critères de qualité (`cadrage`, `src/modele_final.py`)

| Conseil affiché | Condition |
|---|---|
| Rapprochez-vous | visage < 20 % du petit côté de l'image, ou < 60 px sur l'image envoyée |
| Montrez tout le visage | repères non plausibles (distance aux formes CatFLW) |
| Redressez le téléphone | inclinaison > 30° |
| Mettez-vous bien en face | dissymétrie nez-yeux > 0,5 |
| Il fait trop sombre | luminosité moyenne du visage < 45 sur 255 |
| Bougez moins vite | variance du laplacien < 100 (visage réduit à 160 px) |

Ce sont des réglages pratiques. Leur effet sur la précision n'a pas été mesuré.

### Calcul sur le téléphone

[LiteRT.js 2.6.0](https://developers.google.com/edge/litert/web) (Google, Apache 2.0, dans `web/litert/`) exécute `cat_face_landmarks_full.tflite` avec WebGPU. Entrée : recadrage 384 × 384, valeurs de 0 à 1. Si WebGPU manque, ou si une image prend plus de 70 ms, le serveur pose les repères. Le bouton affiche « Préparation du scan… » pendant le chargement (20 secondes au plus).

### Vitesses mesurées (PC, RTX 3070)

| Étape | Temps par image |
|---|---|
| Première version du scan, serveur, avec le réseau local | environ 230 ms |
| Suivi par le serveur, avec le réseau local | 80 ms |
| Repères dans le navigateur, WebGPU | 8 à 16 ms |
| Repères dans le navigateur, sans GPU | 276 ms |

Essai du 26 décembre 2026 dans Chrome, avec comme caméra une vidéo d'une vraie photo de chat qui se déplace, tourne de 12° et s'approche (`tests/navigateur/video_essai.py`, `tests/navigateur/essai_scan.mjs`) :

| | Caméra | Repères affichés | Pertes | Erreur médiane (95e centile), en % de l'écart entre les yeux |
|---|---|---|---|---|
| Avec WebGPU | 28,4 images/s | 27,0 images/s | 0 | 3,4 (3,9) |
| Sans, repères posés par le serveur | 27,3 images/s | 8,0 mesures/s | 1 | 3,5 (5,3) |

L'erreur compare aux repères annotés à la main, en prenant la position la plus proche de la trajectoire. Un seul chat, bien éclairé : c'est un essai de fluidité, pas de précision.

Essai précédent, sur un chat **dessiné et simulé** : écart moyen de 3 % de la taille du visage, aucune perte. Sur une vraie photo déplacée de 15 % du visage par image : erreur moyenne de 0,8 %. Sur téléphone, l'utilisateur a jugé la version précédente fluide ; la version actuelle n'y a pas encore été essayée.

## Signes expliqués (`signes`, `src/modele_final.py`)

Calculés sur le visage aligné, puis situés parmi 7 984 photos de chats ordinaires. « Présent » à partir du rang 70.

| Signe | Mesure | Plus marqué en cas de douleur |
|---|---|---|
| Oreilles tournées vers les côtés | angle base-pointe par rapport à la verticale | 96 % des 25 chats |
| Yeux plus fermés | hauteur / largeur de l'œil | 88 % |
| Oreilles basses | longueur de l'oreille / écart entre les yeux | 80 % |

Vérification : `python -m src.signes`. Ces signes décrivent le visage ; ils ne calculent pas le score et ne sont pas des scores FGS. Museau et moustaches : aucune différence mesurable avec ces repères.

## Correction selon la race (`src/races.py`)

Le décalage moyen des visages neutres de la race, par rapport à l'européen, est retiré du score avant la réponse. Seules les 11 races vérifiées sur d'autres photos sont proposées. Le choix est facultatif et mémorisé dans le navigateur. Les signes affichés ne sont pas corrigés. Détail et résultats : [PISTES.md](PISTES.md).

## Interface du serveur

| Adresse | Entrée | Sortie |
|---|---|---|
| `POST /api/analyser` | `photos` (1 à 5, 15 Mo chacune au plus), `forcer`, `race` (facultatif) | `niveau` (faible, incertain, possible, fort), `indice`, `bas`, `haut`, `rang`, `signes`, refus par photo |
| `POST /api/cadrer` | `image` (2 Mo au plus), `suivi`, `echelle` | `conseil` (vide si l'image est bonne), `reperes` |
| `GET /api/infos` | | fiabilité affichée, races corrigées, avertissement |
| `GET /modeles/reperes`, `/modeles/visage`, `/litert/...` | | modèles et moteur pour le navigateur |

Réponse « je ne sais pas » : score à moins d'une marge du seuil. `PART_MARGE` (0,5) règle le compromis : 1 donne 84 % de précision et 69 % de réponses, 0,5 donne 80 % et 84 % (5 photos, en clinique).

## Accès depuis le téléphone et sécurité

- La caméra en direct exige HTTPS, d'où un certificat fait maison dans `web/certificat/` et l'avertissement du navigateur. Il n'est pas dans le dépôt : chacun crée le sien.
- Le serveur écoute sur l'adresse Wi-Fi seulement, pas sur les autres réseaux du PC. Il n'y a pas de mot de passe : tout appareil du même Wi-Fi peut l'ouvrir.
- `cle.pem` n'est pas servie (testé) et ne doit pas être partagée.
- Créer le certificat (Git Bash), et le refaire si l'adresse du PC change :

```bash
mkdir -p web/certificat
MSYS_NO_PATHCONV=1 openssl req -x509 -newkey rsa:2048 -nodes -days 365 -subj "/CN=chat-douleur" -addext "subjectAltName=IP:ADRESSE_DU_PC" -keyout web/certificat/cle.pem -out web/certificat/cert.pem
```

## Limites

- La précision en mode scan n'a pas été mesurée ; 80 % vient d'images de clinique.
- Un chat très mobile ou une lumière faible donne des images floues, que le scan écarte.
- Un seul chat est suivi à la fois.

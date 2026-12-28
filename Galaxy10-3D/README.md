# Galaxy10 — explorer le CNN en 3D

Le bouton en haut à droite masque les panneaux. Échap restaure les commandes. Dans la carte de résultats, alterner entre la vue originale et les huit orientations change les scores affichés. La scène représente toujours la vue originale.

Extraire tout le ZIP et ouvrir index.html dans Chrome, Edge ou Firefox avec WebGL 2. Le fichier app.js doit rester à côté. Tout fonctionne localement. Aucun compte, GPU dédié ou téléchargement de données requis.

Glisser pour tourner, molette pour zoomer, clic droit pour déplacer. « Traverser » lance un trajet de caméra. La barre horizontale permet de scruter une étape. Espace suspend ou relance la propagation. Les dix vignettes changent de galaxie. Réduire la densité sur une machine lente.

## Modifier le programme
- index.html contient l’interface et le style.
- ui.js gère les icônes et les panneaux.
- src.js contient la caméra, les contrôles, les courbes et les shaders GLSL.
- app.js est la version compilée, incluant Three.js et les données.
- data/graph.json contient les valeurs précalculées des dix exemples.
- prepare.py, model.py et les deux fichiers NPZ permettent de régénérer les données à partir du CNN entraîné.

Pour modifier src.js, installer Node.js 22 ou 24 avec npm, ouvrir un terminal dans ce dossier et exécuter :

    npm ci
    npm start

Ouvrir http://127.0.0.1:8080 et arrêter avec Ctrl+C. Après modification, exécuter npm run build dans un autre terminal et actualiser la page. Pour le style seul, actualiser la page ouverte en double-cliquant sur index.html, ou relancer le serveur.

Optionnel, pour recalculer les données avec Python 3.11 ou 3.12 :

    python -m pip install torch numpy pillow
    python prepare.py
    npm run build

## Lecture
Les colonnes représentent les trois canaux de l’image, quatre blocs (16, 32, 64 et 96 canaux), le vecteur de 864 valeurs et les dix scores. Pour les blocs on affiche le maximum spatial par canal après pooling. Les intensités sont relatives à chaque couche. Chaque noyau 3 × 3 est résumé par son coefficient signé le plus fort après intégration de la normalisation par lot. Les lignes violettes relient chaque canal aux neuf valeurs fournies par le pooling adaptatif. Les 8 640 connexions de la couche linéaire utilisent leurs poids réels. Le reste est une représentation pédagogique, pas une simulation de la durée du calcul. Les scores sur huit vues sont calculés séparément. La démo ne réentraîne pas le modèle.

Images redimensionnées à 96 × 96 et étiquettes traduites. W. Henry Leung et Jo Bovy, Galaxy10 DECaLS, https://doi.org/10.5281/zenodo.10845026 — https://creativecommons.org/licenses/by/4.0/
Three.js est fourni sous licence MIT (LICENSE-three.txt).

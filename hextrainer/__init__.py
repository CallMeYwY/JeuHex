"""Centre d'entraînement pour réseaux de neurones jouant au Hex.

Application distincte du jeu : elle réutilise ses règles (`hexgame.engine`),
son IA à règles (`hexgame.ai`, réécrite ici en version rapide) et son style
graphique (`hexgame.app`), mais ne modifie rien du jeu lui-même.

Les réseaux se déposent dans le dossier `reseaux/` à la racine du projet.
"""

MIN_SIZE, MAX_SIZE = 3, 25

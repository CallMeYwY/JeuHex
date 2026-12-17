# Hex

Rouge relie le haut au bas du plateau et bleu relie la gauche à la droite. La première chaîne continue gagne. Après le premier coup, le second joueur peut échanger les couleurs.

## Lancer le jeu

Depuis le dossier du projet, utilisez le même environnement Python pour le jeu et le centre d’entraînement. Le projet a été testé avec Python 3.10.

```sh
python3 -m pip install -r requirements.txt
python3 main.py
```

Choisissez le format de la prochaine partie et cliquez sur **Nouvelle partie**. Le jeu accepte les tailles impaires à partir de 3, y compris via le champ libre.

| Mode | Fonctionnement |
|---|---|
| **À deux** | Deux joueurs se relaient sur le même écran. |
| **Ordi à règles** | L’ordinateur décide seul selon l’échange, les victoires et blocages immédiats, puis les chemins. |
| **Défier HexNet** | Cliquez sur le nom à droite pour choisir le profil à affronter. |
| **Duel IA** | Choisissez **IA · scripts** ou **IA · HexNet**, puis deux joueurs différents. |
| **Tournoi IA** | Choisissez le type d’IA. Les demi-finales opposent user1 à user4 et user2 à user3. Passez ensuite à la finale depuis la barre latérale. |

Pour choisir directement votre adversaire en 7 × 7, utilisez l’une de ces commandes.

```sh
python3 main.py --ai --size 7
python3 main.py --hexnet user2 --size 7
```

## Entraîner son joueur sur son ordinateur

**Chaque joueur commence avec le même HexNet non entraîné.** Aucun poids appris n’est fourni. Le jeu et le bac à sable ne modifient jamais les poids. Si aucune sauvegarde n’existe pour ce profil et cette taille, le jeu affiche **HexNet neuf** après son premier coup. L’ordi à règles reste un adversaire distinct.

1. Répartissez les profils `user1` à `user4` entre les joueurs et convenez d’une taille de plateau.
2. Sur votre ordinateur, ouvrez **Entraînement** depuis le jeu ou lancez `python3 trainer.py --joueur user2 --taille 7`. Sélectionnez votre profil en haut de la fenêtre.
3. Gardez **hexnet** comme réseau. Choisissez **Autojeu**, **Ordi à règles**, **Aléatoire** ou **Parties** pour rejouer des parties enregistrées. Les fichiers `parties/*.jsonl` contiennent les coups des parties, sans poids de réseau.
4. Cliquez sur **Lancer l’entraînement**. **Turbo** privilégie la vitesse. **Rapide** et **Lent** montrent chaque coup. **Mettre en pause** termine la session et enregistre la progression.
5. Pour tester vos nouveaux poids, lancez une nouvelle partie avec le même profil et la même taille. Le jeu conserve les poids chargés pour la durée du match ou du tournoi.

Le centre accepte toute taille impaire de 3 à 25. Chaque profil a une sauvegarde par taille. Pour `user2` en 7 × 7, elle se trouve dans `reseaux/hexnet/sauvegardes/user2/taille_7/`. Ce dossier contient les poids `poids.pt`, l’état de l’optimiseur `adam.pt` et les courbes `journal.json`. Le centre reprend la progression à la prochaine session. La variable `HEXTRAINER_SAUVEGARDES` permet de choisir une autre racine, commune au jeu et au centre.

**Pour réunir les joueurs sur le même ordinateur**, chaque participant peut transmettre sa copie de `poids.pt` après la pause. Sur l’ordinateur du tournoi, placez chaque fichier dans le dossier du bon profil et de la bonne taille. Sauvegardez tout profil existant avant de le remplacer. Les sauvegardes restent locales et Git les ignore. Ouvrez **Tournoi IA**, choisissez **IA · HexNet** et lancez la partie.

### Commandes du centre

La commande `--liste` affiche les réseaux et les parties disponibles. L’option `--console` lance directement l’entraînement local. Limitez sa durée avec `--parties` ou `--duree` en secondes.

```sh
python3 trainer.py --liste
python3 trainer.py --console --joueur user2 --taille 7 --adversaire regles --parties 100
python3 trainer.py --console --joueur user3 --taille 9 --adversaire parties --fichier parties/regles_9.jsonl --duree 600
```

Pour ajouter des parties jouées par l’ordi à règles, utilisez `python3 trainer.py --generer 500 --taille 9`. Une ligne JSON représente une partie.

```json
{"taille": 7, "coups": ["D4", "echange", "C3", "E2"], "gagnant": "rouge", "joueurs": ["regles", "regles"]}
```

## Suivre les décisions

- **Réflexion des IA** ouvre une seconde fenêtre pendant la partie. Le schéma de l’ordi à règles indique les étapes consultées et entoure la règle décisive. Il affiche les cinq meilleurs scores si des chemins ont été comparés. Pour HexNet, la fenêtre affiche les probabilités des cases, l’estimation de la position et l’origine des poids.
- Dans le **centre d’entraînement**, survolez un neurone pour voir ses connexions. Les deux sorties de HexNet donnent les probabilités des coups et la valeur de la position. La colonne centrale montre six cartes sur 32 par convolution. Le **bac à sable** permet d’essayer des positions sans apprentissage.
- La barre d’évaluation du jeu compare les chemins les plus courts. L’avantage est positif pour rouge et négatif pour bleu. Il reste attaché à la couleur lors d’un échange.
- **Délai IA** règle la pause avant chaque coup. La valeur par défaut est 400 ms. Saisissez 0 pour avancer dès que le calcul se termine.

Les raccourcis du jeu sont **N** pour recommencer, **U** pour annuler le dernier tour, **E** pour échanger les couleurs et **H** pour l’aide.

## Personnaliser les IA

En mode **IA · scripts**, le dossier `IA` contient les quatre stratégies `user1.py` à `user4.py`. Personnalisez `choose_action(game)` puis relancez le jeu. La fonction reçoit une copie de la partie et joue pour `game.current_player`, dont la couleur est `game.turn`. Elle renvoie une case de `game.legal_moves()` sous forme de tuple `(ligne, colonne)` indexé à partir de zéro, ou `"swap"` si `game.can_swap` l’autorise.

Le centre accepte aussi des réseaux personnalisés et le perceptron NumPy `exemple_mlp`. Le [guide des réseaux](reseaux/README.md) décrit leur interface. L’ancien script CSV `hexgame/train.py` reste disponible pour les expériences hors du centre. Le jeu et le centre n’ont pas besoin de `parties.csv`.

Les tests du jeu et de l’intégration HexNet s’exécutent sans entraînement avec `python3 -m unittest tests.test_engine tests.test_app tests.test_hexnet`. La suite complète `python3 -m unittest` contient aussi des tests d’apprentissage en dossiers temporaires.

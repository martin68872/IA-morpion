# IA Morpion

![Entraînement de l'IA](IA_MORPION_cpt.png)

Une IA qui apprend **seule** à jouer au morpion grâce au **Deep Q-Learning** (apprentissage par renforcement). Une fois entraînée, **on peut l'affronter**.

On ne lui donne aucune stratégie. Elle commence par jouer au hasard, puis elle s'améliore en enchaînant des milliers de parties : elle reçoit une récompense quand elle gagne et une pénalité quand elle perd.

Ce projet fait suite à mon [IA Snake](https://github.com/martin68872/snake-deep-learning). J'ai adapté la même méthode à un jeu à deux joueurs, tour par tour.

## Lancer le projet

**Prérequis :** Python 3.10 ou plus récent

```bash
cd IA-morpion
pip install -r requirements.txt
python game_AI.py
```

> Lance le programme depuis le dossier du projet, sinon il ne trouvera pas le dossier `src/` ni le modèle sauvegardé.

Laisse l'IA s'entraîner **au moins 2 000 à 3 000 parties** (environ une minute) avant de l'affronter.

## Commandes

| Action | Effet |
|---|---|
| **Espace** | passer de l'entraînement à « jouer contre l'IA » (et inversement) |
| **Clic** | poser ton rond (tu joues **O**, l'IA joue **X** et commence) |
| **Clic en fin de partie** | relancer une partie |
| **M / L** | accélérer / ralentir l'entraînement |
| **Fermer la fenêtre** | sauvegarder et afficher la courbe du % de victoires |

Pendant l'entraînement, la bande du haut affiche :
- le numéro de la partie
- la part de coups joués au hasard
- le bilan des 100 dernières parties : **V**ictoires, **N**uls, **D**éfaites

## Comment fonctionne l'IA

### 1. Ce qu'elle voit
Les **9 cases** du plateau : `1` = sa croix, `-1` = rond adverse, `0` = case vide.

```
 0 | 1 | 2
---+---+---
 3 | 4 | 5
---+---+---
 6 | 7 | 8
```

### 2. Ce qu'elle décide
Un réseau de neurones (**9 → 128 → 9**) donne une note à chacune des 9 cases. L'IA joue la **case libre** qui a la meilleure note, donc elle ne peut jamais jouer un coup interdit.

### 3. Comment elle apprend
| Résultat | Récompense |
|---|---|
| Victoire | **+10** |
| Match nul | **+2** |
| Défaite | **−10** |

- **Formule de Bellman** : la valeur d'un coup = sa récompense immédiate + 0,9 × la meilleure note possible au coup suivant (en ne regardant que les cases libres). C'est ce qui lui permet de comprendre qu'un coup qui ne gagne pas tout de suite peut préparer une victoire.
- **Mémoire courte** : après chaque coup, elle apprend de ce qu'elle vient de faire.
- **Mémoire longue** : à la fin de chaque partie, elle réapprend sur 64 souvenirs tirés au hasard parmi les 100 000 derniers.
- **Exploration** : au début, elle joue 100 % de ses coups au hasard. Cette part descend jusqu'à 5 % au bout de 2 000 parties.

### 4. Son adversaire d'entraînement
La moitié du temps, l'adversaire joue **malin** : il gagne s'il le peut, sinon il bloque l'IA. Le reste du temps, il joue **au hasard**.

Contre un adversaire qui ne joue qu'au hasard, l'IA gagnerait sans rien apprendre de solide. Ici, elle est obligée d'apprendre à attaquer **et** à se défendre.

## Résultats

Mesurés après **3 000 parties d'entraînement** (moins d'une minute), sans aucun coup au hasard :

| Adversaire | Victoires | Nuls | Défaites |
|---|---|---|---|
| Adversaire d'entraînement (moitié malin, moitié hasard) | **86 %** | 11 % | 3 % |
| Adversaire qui joue toujours le meilleur coup immédiat | **53 %** | 34 % | 12 % |

L'IA n'est pas encore imbattable : voir les pistes d'amélioration ci-dessous.

## Structure du projet

```
IA-morpion/
├── game_AI.py         # le jeu (plateau, victoires, adversaire, affichage) + boucle principale
├── requirements.txt   # bibliothèques à installer
├── src/
│   └── agent.py       # le cerveau : réseau de neurones, entraîneur, mémoire, choix des coups
└── model/
    └── model.pth      # cerveau sauvegardé (créé automatiquement)
```

Le cerveau est **sauvegardé** à chaque appui sur Espace et à la fermeture. Il est **rechargé automatiquement** au lancement suivant. Pour repartir de zéro, il suffit de supprimer `model/model.pth`.

## Technologies

| Outil | Rôle |
|---|---|
| **Python** | langage du projet |
| **PyTorch** | réseau de neurones et apprentissage |
| **NumPy** | plateau de jeu et détection des victoires |
| **Pygame** | interface graphique, souris et clavier |
| **Matplotlib** | courbe de progression |

## Pistes d'amélioration

- Entraîner l'IA **contre elle-même** plutôt que contre un adversaire aux règles fixes, pour qu'elle continue à progresser
- Laisser le joueur **choisir qui commence**, et apprendre à l'IA à jouer aussi en second
- Ajouter un **choix de difficulté**

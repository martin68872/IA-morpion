# Projet en deep Q learning pour un morpion (meme principe que le Snake)
# L'IA joue les croix (X = 1), l'adversaire joue les ronds (O = -1)
#
# Touches :
#   ESPACE : passer de l'entrainement a "jouer contre l'IA" (et inversement)
#   M / L  : accelerer / ralentir l'entrainement
#   En mode jeu : cliquer sur une case pour jouer (clic quand la partie est finie = rejouer)
import random
import sys
from collections import deque

import numpy as np
import pygame
import matplotlib.pyplot as plt
from src.agent import Agent, EPSILON_PARTIES

pygame.init()

# Constantes
HEADER_HEIGHT = 80                                  # hauteur de la bande de texte en haut
CELL_SIZE = 200                                     # taille d'une case en pixels
SCREEN_WIDTH = 3 * CELL_SIZE
SCREEN_HEIGHT = 3 * CELL_SIZE + HEADER_HEIGHT
SPEED = 500                                         # images par seconde pendant l'entrainement

# Recompenses donnees a l'IA selon le resultat : 1 = gagne, 0 = nul, -1 = perdu
#   gagner  -> +10 : c'est l'objectif
#   nul     -> +2  : un peu positif, car contre un bon adversaire le nul est souvent le mieux possible
#   perdre  -> -10 : a eviter absolument
# Pendant la partie (aucun gagnant encore) la recompense est 0
RECOMPENSES = {1: 10, 0: 2, -1: -10}

# Couleurs
HEADER_COLOR = (40, 44, 52)
BACKGROUND_COLOR = (35, 35, 35)
LINE_COLOR = (180, 180, 180)
CROIX_COLOR = (70, 130, 180)   # bleu
ROND_COLOR = (230, 90, 90)     # rouge
TEXT_COLOR = (255, 255, 255)

# Creer l'interface graphique
screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
pygame.display.set_caption("Morpion IA")
clock = pygame.time.Clock()
font = pygame.font.Font(None, 32)


# Affiche la courbe du % de victoires quand on ferme la fenetre
def plot(pourcentages):
    plt.plot(pourcentages, label='% victoires (100 dernieres parties)')
    plt.legend()
    plt.show()


class MorpionAI:
    def __init__(self):
        self.reset()

    # Vide le plateau pour une nouvelle partie
    def reset(self):
        # Plateau de 3 x 3 : 0 = case vide | 1 = croix | -1 = rond
        self.board = np.zeros((3, 3))

    # Ce que "voit" l'IA : le plateau mis "a plat" en 9 nombres
    #   [[a, b, c],
    #    [d, e, f],   ->  [a, b, c, d, e, f, g, h, i]
    #    [g, h, i]]
    # Les cases sont donc numerotees de 0 (en haut a gauche) a 8 (en bas a droite)
    def get_state(self):
        return self.board.flatten()

    # Pose le pion du joueur (1 ou -1) sur la case (0 a 8). Renvoie False si la case est prise.
    def jouer(self, case, joueur):
        ligne = case // 3    # division entiere : ex. case 5 -> ligne 1
        colonne = case % 3   # reste de la division : ex. case 5 -> colonne 2
        if self.board[ligne][colonne] != 0:
            return False
        self.board[ligne][colonne] = joueur
        return True

    # Renvoie 1 si les croix ont gagne, -1 si les ronds ont gagne, None sinon
    # np.all(trio == 1) verifie que les 3 cases du trio valent 1
    def check_winner(self):
        # Lignes et colonnes : self.board[i] = ligne i, self.board[:, i] = colonne i
        for i in range(3):
            for trio in (self.board[i], self.board[:, i]):
                if np.all(trio == 1):
                    return 1
                if np.all(trio == -1):
                    return -1
        # Les deux diagonales : np.diag prend la diagonale \, np.fliplr retourne le plateau pour avoir l'autre /
        for diag in (np.diag(self.board), np.diag(np.fliplr(self.board))):
            if np.all(diag == 1):
                return 1
            if np.all(diag == -1):
                return -1
        return None

    # 1 = croix gagne | -1 = rond gagne | 0 = match nul | None = partie en cours
    def resultat(self):
        gagnant = self.check_winner()
        if gagnant is not None:
            return gagnant
        if np.all(self.board != 0):  # plus aucune case vide et pas de gagnant -> match nul
            return 0
        return None

    # Cherche une case qui fait gagner "joueur" tout de suite (None s'il n'y en a pas)
    def coup_gagnant(self, joueur):
        for case in range(9):
            if self.jouer(case, joueur):              # on essaie la case...
                gagne = self.check_winner() == joueur
                self.board[case // 3][case % 3] = 0   # ...et on l'enleve
                if gagne:
                    return case
        return None

    # L'adversaire d'entrainement : la moitie du temps il joue malin, sinon au hasard
    # Pourquoi ? Contre un adversaire 100% au hasard, l'IA gagne sans rien apprendre de solide.
    # Comme il gagne et bloque quand il le peut, l'IA est obligee d'apprendre a attaquer ET a se defendre.
    # Le hasard restant lui fait voir des situations variees.
    def coup_adversaire(self):
        if random.random() < 0.5:
            case = self.coup_gagnant(-1)        # 1) gagner si possible
            if case is None:
                case = self.coup_gagnant(1)     # 2) sinon bloquer l'IA
            if case is not None:
                return case
        cases_libres = [i for i in range(9) if self.get_state()[i] == 0]
        return random.choice(cases_libres)      # 3) sinon au hasard

    # Joue UN tour pendant l'entrainement : l'IA joue la case "action" (0 a 8), puis l'adversaire repond
    # Renvoie (recompense, partie_finie, resultat)
    # On attend la reponse de l'adversaire avant de rendre la main a l'IA : comme ca, le "plateau suivant"
    # qu'elle apprend est celui ou c'est de nouveau a elle de jouer (comme le prochain tour du Snake)
    def play_step(self, action):
        self.jouer(action, 1)
        res = self.resultat()

        if res is None:  # la partie continue -> l'adversaire joue
            self.jouer(self.coup_adversaire(), -1)
            res = self.resultat()

        if res is None:  # toujours personne -> recompense 0, la partie continue
            return 0, False, None
        return RECOMPENSES[res], True, res  # partie finie -> recompense selon le resultat

    # Dessine tout l'ecran (TOUT S'EMPILE : on dessine du fond vers le devant)
    # ligne1 / ligne2 = les 2 lignes de texte de la bande du haut
    def draw(self, ligne1, ligne2):
        screen.fill(BACKGROUND_COLOR)

        # Bande du haut avec 2 lignes de texte
        pygame.draw.rect(screen, HEADER_COLOR, (0, 0, SCREEN_WIDTH, HEADER_HEIGHT))
        screen.blit(font.render(ligne1, True, TEXT_COLOR), (15, 12))
        screen.blit(font.render(ligne2, True, TEXT_COLOR), (15, 45))

        # Les 2 lignes verticales et les 2 lignes horizontales
        for i in (1, 2):
            pygame.draw.line(screen, LINE_COLOR, (i * CELL_SIZE, HEADER_HEIGHT), (i * CELL_SIZE, SCREEN_HEIGHT), 5)
            pygame.draw.line(screen, LINE_COLOR, (0, HEADER_HEIGHT + i * CELL_SIZE), (SCREEN_WIDTH, HEADER_HEIGHT + i * CELL_SIZE), 5)

        # Les pions
        marge = 40  # espace entre le bord de la case et le pion
        for case in range(9):
            x = (case % 3) * CELL_SIZE             # coin haut-gauche de la case
            y = (case // 3) * CELL_SIZE + HEADER_HEIGHT
            pion = self.board[case // 3][case % 3]
            if pion == 1:    # croix = 2 traits en diagonale
                pygame.draw.line(screen, CROIX_COLOR, (x + marge, y + marge), (x + CELL_SIZE - marge, y + CELL_SIZE - marge), 15)
                pygame.draw.line(screen, CROIX_COLOR, (x + CELL_SIZE - marge, y + marge), (x + marge, y + CELL_SIZE - marge), 15)
            elif pion == -1:  # rond = cercle au centre de la case
                pygame.draw.circle(screen, ROND_COLOR, (x + CELL_SIZE // 2, y + CELL_SIZE // 2), CELL_SIZE // 2 - marge, 12)

        # Affiche a l'ecran tout ce qu'on vient de dessiner
        pygame.display.flip()


# Transforme un clic (x, y) en numero de case (0 a 8), ou None si on clique dans la bande du haut
def case_cliquee(position):
    x, y = position
    if y < HEADER_HEIGHT:
        return None
    # ligne = (y sans la bande du haut) // taille d'une case, colonne = x // taille d'une case
    # numero de case = ligne * 3 + colonne
    return ((y - HEADER_HEIGHT) // CELL_SIZE) * 3 + x // CELL_SIZE


# Fait jouer l'IA contre l'humain : son meilleur coup, sans hasard (explore=False), et sans apprendre
def ia_joue(game, agent):
    game.jouer(agent.get_action(game.get_state(), explore=False), 1)


# Boucle principale : gere les 2 modes (entrainement et jeu contre l'humain)
def train():
    global SPEED
    agent = Agent()      # le cerveau
    game = MorpionAI()   # le jeu

    # Si un cerveau est deja sauvegarde, on le recharge pour continuer son entrainement
    # (et on saute la phase ou il joue beaucoup au hasard, il a deja appris)
    if agent.model.load():
        print("Modele charge !")
        agent.n_games = EPSILON_PARTIES

    mode = "entrainement"                    # "entrainement" ou "jeu"
    derniers_resultats = deque(maxlen=100)   # resultats des 100 dernieres parties (1, 0 ou -1)
    courbe = []                              # % de victoires apres chaque partie (pour le graphique)

    while True:
        # ---------- Evenements (clavier, souris, fermeture) ----------
        for event in pygame.event.get():
            # Fermeture de la fenetre : on sauvegarde le cerveau et on affiche la courbe
            if event.type == pygame.QUIT:
                agent.model.save()
                pygame.quit()
                plot(courbe)
                sys.exit()

            if event.type == pygame.KEYDOWN:
                # ESPACE : on sauvegarde, on change de mode et on recommence une partie
                if event.key == pygame.K_SPACE:
                    agent.model.save()
                    mode = "jeu" if mode == "entrainement" else "entrainement"
                    game.reset()
                    if mode == "jeu":
                        ia_joue(game, agent)  # l'IA commence
                # M / L : accelerer / ralentir l'entrainement
                elif event.key == pygame.K_m:
                    SPEED += 100
                elif event.key == pygame.K_l:
                    SPEED = max(10, SPEED - 100)

            # Clic de souris (seulement en mode jeu)
            if event.type == pygame.MOUSEBUTTONDOWN and mode == "jeu":
                if game.resultat() is not None:  # partie finie -> on recommence, l'IA commence
                    game.reset()
                    ia_joue(game, agent)
                else:
                    # L'humain pose son rond. Si la case etait libre ET que la partie continue, l'IA repond
                    case = case_cliquee(event.pos)
                    if case is not None and game.jouer(case, -1) and game.resultat() is None:
                        ia_joue(game, agent)

        # ---------- Mode entrainement : un coup de l'IA (comme dans le Snake) ----------
        if mode == "entrainement":
            # 1) L'IA observe le plateau (les 9 cases)
            state_old = game.get_state()

            # 2) Elle choisit une case (au hasard ou avec son reseau de neurones)
            action = agent.get_action(state_old)

            # 3) On joue : coup de l'IA + reponse de l'adversaire, le jeu renvoie la recompense
            reward, done, res = game.play_step(action)

            # 4) L'IA observe le nouveau plateau
            state_new = game.get_state()

            # 5) Apprentissage immediat sur ce seul coup (memoire courte)
            agent.train_short_memory(state_old, action, reward, state_new, done)

            # 6) On garde ce coup en memoire pour le reutiliser plus tard
            agent.remember(state_old, action, reward, state_new, done)

            # Fin de partie
            if done:
                game.draw(*texte_entrainement(agent, derniers_resultats))  # on montre le plateau final avant de l'effacer
                game.reset()
                agent.n_games += 1

                # Apprentissage sur un paquet de souvenirs pris au hasard (memoire longue)
                agent.train_long_memory()

                # Statistiques : on ajoute le resultat et on calcule le % de victoires sur les 100 dernieres parties
                derniers_resultats.append(res)
                courbe.append(100 * derniers_resultats.count(1) / len(derniers_resultats))

            # 7) Affichage, et on limite la vitesse a SPEED images par seconde
            game.draw(*texte_entrainement(agent, derniers_resultats))
            clock.tick(SPEED)

        # ---------- Mode jeu : on attend les clics de l'humain ----------
        # (rien ne se passe ici tant que l'humain ne clique pas : tout est gere dans les evenements plus haut)
        else:
            # Message a afficher selon le resultat de la partie (None = partie en cours)
            messages = {None: "A toi de jouer (tu es O)", 1: "L'IA a gagne !", -1: "Tu as gagne !", 0: "Match nul"}
            ligne2 = "Clique pour rejouer" if game.resultat() is not None else "ESPACE = retour a l'entrainement"
            game.draw(messages[game.resultat()], ligne2)
            clock.tick(30)  # 30 images par seconde suffisent quand un humain joue


# Prepare les 2 lignes de texte affichees pendant l'entrainement
# V = victoires, N = nuls, D = defaites (sur les 100 dernieres parties)
def texte_entrainement(agent, resultats):
    ligne1 = f"Entrainement - Partie {agent.n_games}  (hasard {int(agent.epsilon * 100)}%)"
    ligne2 = f"100 dern. : V {resultats.count(1)}  N {resultats.count(0)}  D {resultats.count(-1)}   ESPACE = jouer"
    return ligne1, ligne2


if __name__ == '__main__':
    train()

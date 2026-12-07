import os
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# Hyperparametres --> permettent de controler l'apprentissage de notre IA (les memes idees que dans le Snake)

# Vitesse d'apprentissage : grande valeur = apprend plus vite mais de facon instable, petite = plus sur
LR = 0.001

# Importance des recompenses futures (entre 0 et 1)
# 0.9 = une victoire dans 1 coup vaut 90% d'une victoire tout de suite, dans 2 coups 81%, etc.
# L'IA prefere donc gagner vite, mais pense quand meme aux coups suivants
GAMMA = 0.9

# Nombre maximum de souvenirs gardes en memoire (les plus vieux sont oublies)
MEMORY_SIZE = 100_000

# Nombre de souvenirs utilises a chaque entrainement "long" (fin de partie)
BATCH_SIZE = 64

# Hasard (epsilon) : au debut 100% de coups au hasard pour decouvrir le jeu,
# puis ca descend en ligne droite jusqu'a 5% au bout de EPSILON_PARTIES parties.
# On garde 5% pour que l'IA continue a tester de nouveaux coups.
# (Plus lent que dans le Snake : il y a beaucoup plus de situations differentes a decouvrir)
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_PARTIES = 2000

# Dossier ou le cerveau est sauvegarde
MODEL_FOLDER = './model'


# Le reseau de neurones (le "cerveau")
# Entree : les 9 cases du plateau (1 = croix de l'IA, -1 = rond de l'adversaire, 0 = vide)
# Sortie : 9 nombres = la "note" (Q-value) de chaque case. Plus c'est grand, meilleur est le coup.
class LinearQNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        # nn.Linear(a, b) = une couche ou chaque entree est reliee a chaque neurone
        self.linear1 = nn.Linear(input_size, hidden_size)   # entree (9) -> couche cachee (128)
        self.linear2 = nn.Linear(hidden_size, output_size)  # couche cachee (128) -> sortie (9)

    # Calcule les 9 notes a partir du plateau x
    def forward(self, x):
        x = F.relu(self.linear1(x))  # ReLU : remplace les nombres negatifs par 0 (permet d'apprendre des regles non "lineaires")
        return self.linear2(x)

    # Sauvegarde les poids du reseau dans ./model/model.pth (cree le dossier s'il n'existe pas)
    def save(self, file_name='model.pth'):
        os.makedirs(MODEL_FOLDER, exist_ok=True)
        torch.save(self.state_dict(), os.path.join(MODEL_FOLDER, file_name))

    # Renvoie True si un modele sauvegarde a ete trouve et charge
    def load(self, file_name='model.pth'):
        chemin = os.path.join(MODEL_FOLDER, file_name)
        if os.path.exists(chemin):
            self.load_state_dict(torch.load(chemin, weights_only=True))
            return True
        return False


# L'entraineur : il corrige le reseau apres chaque experience
class QTrainer:
    def __init__(self, model, lr, gamma):
        self.model = model
        self.gamma = gamma
        # Adam = l'algorithme qui modifie les poids du reseau pour reduire l'erreur
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        # MSE = erreur quadratique moyenne : mesure l'ecart entre ce que le reseau predit et ce qu'il devrait predire
        self.criterion = nn.MSELoss()

    # state      = plateau avant le coup
    # action     = numero de la case jouee (0 a 8)
    # reward     = recompense recue
    # next_state = plateau apres le coup de l'IA ET la reponse de l'adversaire
    # done       = partie terminee ou non
    def train_step(self, state, action, reward, next_state, done):
        # PyTorch travaille avec des tensors, pas avec des listes Python, donc on convertit
        state = torch.tensor(np.array(state), dtype=torch.float)
        next_state = torch.tensor(np.array(next_state), dtype=torch.float)

        # Si on a un seul echantillon, on le transforme en "paquet" de 1 : (9,) -> (1, 9)
        # car le reseau attend toujours un paquet d'exemples
        if len(state.shape) == 1:
            state = state.unsqueeze(0)
            next_state = next_state.unsqueeze(0)
            action = (action,)
            reward = (reward,)
            done = (done,)

        # Ce que le reseau pense actuellement
        pred = self.model(state)

        # Ce qu'il AURAIT du penser (la "cible")
        # .detach() "fige" la cible : le reseau doit se rapprocher d'elle, pas la modifier en meme temps
        target = pred.clone().detach()
        for i in range(len(done)):
            # Partie finie : il n'y a pas de suite, la vraie valeur du coup = juste la recompense
            Q_new = reward[i]

            # Partie pas finie : FORMULE DE BELLMAN
            # valeur du coup = recompense maintenant + gamma * (meilleure note possible au coup suivant)
            # C'est comme ca que l'IA apprend qu'un coup qui ne gagne pas tout de suite
            # peut quand meme etre bon s'il prepare une victoire
            if not done[i]:
                q_next = self.model(next_state[i])
                cases_libres = next_state[i] == 0  # on ne regarde que les cases ou on pourra vraiment jouer
                Q_new = reward[i] + self.gamma * torch.max(q_next[cases_libres]).item()

            # On ne corrige que la note de la case vraiment jouee
            target[i][action[i]] = Q_new

        # Descente de gradient : on calcule l'erreur entre la cible et la prediction,
        # puis on modifie un peu les poids du reseau pour reduire cette erreur
        self.optimizer.zero_grad()
        loss = self.criterion(pred, target)
        loss.backward()
        self.optimizer.step()


# L'agent = l'IA complete. Elle :
#   - choisit une case a jouer
#   - memorise ce qui s'est passe
#   - s'entraine pour devenir meilleure
class Agent:
    def __init__(self):
        self.n_games = 0                         # nombre de parties jouees (sert a baisser le hasard)
        self.epsilon = EPSILON_START             # probabilite de jouer au hasard
        self.memory = deque(maxlen=MEMORY_SIZE)  # memoire : deque = liste qui oublie les plus vieux elements quand elle est pleine
        self.model = LinearQNet(9, 128, 9)       # le cerveau : 9 cases en entree, 128 neurones caches, 9 notes en sortie
        self.trainer = QTrainer(self.model, lr=LR, gamma=GAMMA)  # l'entraineur qui corrige le cerveau

    # Stocke un souvenir : "dans cette situation, j'ai joue cette case, j'ai recu cette recompense, et voila la suite"
    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    # MEMOIRE COURTE : appelee apres chaque coup
    # L'IA apprend tout de suite de ce qu'elle vient de faire (un seul souvenir)
    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)

    # MEMOIRE LONGUE : appelee a la fin de chaque partie
    # On reapprend sur 64 souvenirs tires AU HASARD dans toute la memoire.
    # Pourquoi au hasard ? Les coups d'une meme partie se ressemblent beaucoup : en melangeant
    # des souvenirs de parties differentes, l'IA apprend des regles generales et n'oublie pas le passe
    def train_long_memory(self):
        if len(self.memory) > BATCH_SIZE:
            mini_sample = random.sample(self.memory, BATCH_SIZE)
        else:
            mini_sample = self.memory  # au debut, la memoire est trop petite : on prend tout

        # zip(*...) separe la liste de souvenirs en 5 listes : tous les states, toutes les actions, etc.
        states, actions, rewards, next_states, dones = zip(*mini_sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)

    # Choisit une case. explore=False -> jamais de hasard (quand on joue contre un humain)
    def get_action(self, state, explore=True):
        cases_libres = [i for i in range(9) if state[i] == 0]

        # Le hasard diminue petit a petit avec le nombre de parties
        self.epsilon = max(EPSILON_END, EPSILON_START - self.n_games / EPSILON_PARTIES)

        # Exploration : on joue une case libre au hasard
        if explore and random.random() < self.epsilon:
            return random.choice(cases_libres)

        # Exploitation : le reseau donne une note a chacune des 9 cases
        # (torch.no_grad() = on demande juste une reponse, on n'apprend pas ici, c'est plus rapide)
        with torch.no_grad():
            prediction = self.model(torch.tensor(state, dtype=torch.float))

        # On prend la case LIBRE qui a la meilleure note
        # (on ignore les cases deja prises : l'IA ne peut donc jamais jouer un coup interdit)
        return max(cases_libres, key=lambda i: prediction[i].item())

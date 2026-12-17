"""Réseau partagé par le jeu, le centre d’entraînement et le script CSV."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HexNet(nn.Module):
    """Aucune couche ne dépend de TAILLE : les mêmes poids
    fonctionnent en 7x7, 11x11, 15x15..."""
    def __init__(self, canaux=32, nb_couches=6):
        super().__init__()
        self.entree = nn.Conv2d(3, canaux, kernel_size=3, padding=1)
        self.couches = nn.ModuleList(
            [nn.Conv2d(canaux, canaux, kernel_size=3, padding=1) for _ in range(nb_couches - 1)]
        )
        self.tete_politique = nn.Conv2d(canaux, 1, kernel_size=1)
        self.tete_valeur = nn.Linear(canaux, 1)

    def forward(self, x, activations=None):
        x = F.relu(self.entree(x))
        if activations is not None:
            activations.append(x)
        for couche in self.couches:
            x = F.relu(couche(x))
            if activations is not None:
                activations.append(x)
        politique = self.tete_politique(x).flatten(1)       # un score par case
        moyenne = x.mean(dim=(2, 3))                         # canaux nombres, quelle que soit la taille
        valeur = torch.tanh(self.tete_valeur(moyenne))
        return politique, valeur.squeeze(1)

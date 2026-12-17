"""IA heuristique : gains immédiats, blocages et plus courts chemins.

Ce joueur est volontairement simple, sans apprentissage ni service externe.
"""

import heapq
import math
import threading
from pathlib import Path

from .engine import EMPTY, RED

_neural_model = None
_neural_lock = threading.Lock()


def _load_neural_model():
    global _neural_model
    if _neural_model is not None:
        return _neural_model

    with _neural_lock:
        if _neural_model is not None:
            return _neural_model
        try:
            import numpy as np
            import torch
            import torch.nn as nn
            import torch.nn.functional as F

            class HexNetImpl(nn.Module):
                def __init__(self, channels=32, layers=6):
                    super().__init__()
                    self.entree = nn.Conv2d(3, channels, kernel_size=3, padding=1)
                    self.couches = nn.ModuleList(
                        [nn.Conv2d(channels, channels, kernel_size=3, padding=1)
                         for _ in range(layers - 1)]
                    )
                    self.tete_politique = nn.Conv2d(channels, 1, kernel_size=1)
                    self.tete_valeur = nn.Linear(channels, 1)

                def forward(self, x):
                    x = F.relu(self.entree(x))
                    for convolution in self.couches:
                        x = F.relu(convolution(x))
                    policy = self.tete_politique(x).flatten(1)
                    average = x.mean(dim=(2, 3))
                    value = torch.tanh(self.tete_valeur(average))
                    return policy, value.squeeze(1)

            model = HexNetImpl()
            model_dir = Path(__file__).resolve().parent.parent
            model_path = model_dir / "hex_7x7.pt"
            if not model_path.exists():
                model_path = model_dir / "hex_7x7_supervise.pt"
            if not model_path.exists():
                return None
            model.load_state_dict(torch.load(
                str(model_path), map_location="cpu", weights_only=True
            ))
            model.eval()
            _neural_model = (model, np, torch)
            return _neural_model
        except (ImportError, OSError, RuntimeError, ValueError):
            return None


def neural_action(game):
    """Choisit un coup avec le réseau HexNet 7x7 entraîné."""
    loaded = _load_neural_model()
    if loaded is None:
        return None

    model, np, torch = loaded
    board = np.asarray(game.board, dtype=np.int8)
    input_tensor = np.zeros((1, 3, game.size, game.size), dtype=np.float32)
    input_tensor[0, 0] = board == RED
    input_tensor[0, 1] = board == 2
    input_tensor[0, 2] = 1.0 if game.turn == RED else 0.0

    with torch.no_grad():
        policy, _ = model(torch.from_numpy(input_tensor))
        scores = policy[0].clone()
        occupied = torch.from_numpy((board == 0).flatten()).logical_not()
        scores = scores.masked_fill(occupied, float("-inf"))
        index = int(scores.argmax())
    return divmod(index, game.size)


def connection_cost(game, color):
    """Nombre minimum de cases vides pour joindre les deux bords."""
    size = game.size
    distances = {}
    queue = []
    for i in range(size):
        r, c = (0, i) if color == RED else (i, 0)
        value = game.board[r][c]
        if value in (EMPTY, color):
            cost = int(value == EMPTY)
            distances[(r, c)] = cost
            heapq.heappush(queue, (cost, r, c))
    while queue:
        cost, r, c = heapq.heappop(queue)
        if cost != distances[(r, c)]:
            continue
        if (r if color == RED else c) == size - 1:
            return cost
        for nr, nc in game.neighbors(r, c):
            value = game.board[nr][nc]
            if value not in (EMPTY, color):
                continue
            next_cost = cost + int(value == EMPTY)
            if next_cost < distances.get((nr, nc), math.inf):
                distances[(nr, nc)] = next_cost
                heapq.heappush(queue, (next_cost, nr, nc))
    return size * size + 1


def immediate_action(game):
    """Victoire immédiate, puis blocage d'une victoire adverse, sans mutation."""
    color, opponent = game.turn, 3 - game.turn
    threats = []
    for r, c in game.legal_moves():
        try:
            game.board[r][c] = color
            if game.winning_path(color):
                return r, c
            game.board[r][c] = opponent
            if game.winning_path(opponent):
                threats.append((r, c))
        finally:
            game.board[r][c] = EMPTY
    return threats[0] if threats else None


def choose_action(game, rng=None):
    """Renvoie une case, 'swap', ou None lorsque la partie est finie.

    L'appelant fournit une copie du jeu si le calcul tourne dans un thread.
    Chaque case temporaire est restaurée même en cas d'erreur.
    """
    legal = game.legal_moves()
    if not legal:
        return None
    if game.can_swap:
        row, col, _ = game.moves[0]
        if 0 < row < game.size - 1 and 0 < col < game.size - 1:
            return "swap"
    immediate = immediate_action(game)
    if immediate is not None:
        return immediate
    neural = neural_action(game)
    if neural in game.legal_moves():
        return neural
    color, opponent = game.turn, 3 - game.turn
    best_cell, best_score = legal[0], -math.inf
    scores = []
    middle = (game.size - 1) / 2
    for r, c in legal:
        try:
            game.board[r][c] = color
            own_cost = connection_cost(game, color)
            other_cost = connection_cost(game, opponent)
            adjacent = sum(game.board[nr][nc] == color
                           for nr, nc in game.neighbors(r, c))
            centrality = abs(r - middle) + abs(c - middle)
            score = other_cost * 1.15 - own_cost + adjacent * 0.10 - centrality * 0.025
            scores.append((score, (r, c)))
            if score > best_score:
                best_cell, best_score = (r, c), score
        finally:
            game.board[r][c] = EMPTY
    if rng is not None:
        candidates = [cell for score, cell in scores if score >= best_score - 0.06]
        return candidates[int(rng.integers(len(candidates)))]
    return best_cell

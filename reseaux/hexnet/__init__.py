"""HexNet commun aux quatre joueurs, entraîné et utilisé avec le même encodage."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from hexgame.hexnet import HexNet
from hextrainer.api import BLUE, RED, SWAP, Brain, Decision, Explanation, Layer


def encode(obs):
    """Conserve les trois plans du réseau d'origine, dans l'orientation du jeu."""
    return np.stack((obs.board == RED, obs.board == BLUE,
                     np.full_like(obs.legal, obs.to_play == RED))).astype(np.float32)


def read_weights(path):
    return torch.load(path, map_location="cpu", weights_only=True)


class Reseau(Brain):
    name = "HexNet"
    description = "Six couches de convolution, puis une estimation des coups et de la position."

    def __init__(self, size):
        super().__init__(size)
        # Même départ non entraîné pour tous, sans réinitialiser l'aléatoire des parties.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            self.model = HexNet()
        self.model.eval()
        self.optimizer = None
        self.optimizer_state = None

    @torch.no_grad()
    def _evaluate(self, obs, activations=None):
        x = torch.from_numpy(encode(obs))
        logits, value = self.model(x.unsqueeze(0), activations)
        scores = logits[0].reshape(obs.size, obs.size)
        scores = scores.masked_fill(~torch.from_numpy(obs.legal), -torch.inf)
        return x, scores.flatten().softmax(0).reshape_as(scores), value.item()

    def act(self, obs):
        _, policy, value = self._evaluate(obs)
        # L'échange n'est pas une case. La valeur estime la position des bleus.
        swap = obs.can_swap and value < -0.1
        if obs.can_swap and obs.training and torch.rand(()).item() < 0.1:
            swap = not swap
        if swap:
            move = SWAP
        else:
            index = (torch.multinomial(policy.flatten(), 1) if obs.training
                     else policy.argmax())
            move = divmod(int(index), obs.size)
        return Decision(move, policy.numpy(), value)

    def learn(self, samples):
        if not samples:
            return {}
        if self.optimizer is None:
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
            if self.optimizer_state is not None:
                self.optimizer.load_state_dict(self.optimizer_state)
                self.optimizer_state = None
        self.model.train()
        totals = np.zeros(2)
        # Une partie sur un grand plateau peut contenir des centaines de coups.
        for indices in torch.randperm(len(samples)).split(128):
            batch = [samples[k] for k in indices.tolist()]
            policy_loss, value_loss = self._loss(batch)
            self.optimizer.zero_grad()
            (policy_loss + 0.5 * value_loss).backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            totals += np.array([policy_loss.item(), value_loss.item()]) * len(batch)
        self.model.eval()
        policy, value = totals / len(samples)
        return {"perte_politique": float(policy), "perte_valeur": float(value)}

    def _loss(self, batch):
        x = torch.from_numpy(np.stack([encode(s.obs) for s in batch]))
        legal = torch.from_numpy(np.stack([s.obs.legal for s in batch])).flatten(1)
        logits, values = self.model(x)
        # La valeur suit la couleur, le gain d'une décision suit le joueur après échange.
        targets = torch.tensor([s.color_outcome for s in batch], dtype=torch.float32)
        value_loss = F.mse_loss(values, targets)
        logp = F.log_softmax(logits.masked_fill(~legal, -1e9), dim=1)
        actions = torch.tensor([0 if s.move == SWAP else s.move[0] * s.obs.size + s.move[1]
                                for s in batch])
        selected = logp.gather(1, actions[:, None]).squeeze(1)
        # Supervision par les parties et l'ordi à règles. Renforcement sur nos coups.
        # Ni l'échange ni les coups d'un adversaire aléatoire ne sont des cases à imiter.
        teacher = torch.tensor([s.actor in ("regles", "partie") and s.move != SWAP
                                for s in batch])
        own = torch.tensor([s.actor == "reseau" and s.move != SWAP for s in batch])
        rewards = torch.tensor([s.outcome for s in batch], dtype=torch.float32)
        advantage = rewards - values.detach()
        entropy = -(logp.exp() * logp).sum(1)
        loss = -selected[teacher].sum() - (selected * advantage + 0.01 * entropy)[own].sum()
        return loss / (teacher | own).sum().clamp_min(1), value_loss

    def explain(self, obs):
        activations = []
        x, policy, value = self._evaluate(obs, activations)
        layers = [Layer("Entrée", x.numpy(), channels=("Rouge", "Bleu", "Trait"),
                        note="Trait allumé quand les rouges jouent.")]
        convolutions = [self.model.entree, *self.model.couches]
        for i, (output, conv) in enumerate(zip(activations, convolutions), 1):
            layers.append(Layer(f"Conv. {i}", output[0].numpy(),
                                kernel=conv.weight.detach().numpy(), note="Filtre 3 × 3 et ReLU"))
        last = layers[-1].name
        layers.append(Layer("Coups", policy.numpy(),
                            kernel=self.model.tete_politique.weight.detach().numpy(),
                            note="Probabilité de jouer chaque case libre."))
        # La tête valeur utilise la moyenne spatiale de chaque canal.
        weights = self.model.tete_valeur.weight.detach().numpy()
        area = obs.size ** 2
        layers.append(Layer("Valeur", np.array([value]), source=last,
                            weights=np.repeat(weights / area, area, axis=1),
                            note="Estimation du résultat pour la couleur au trait."))
        return Explanation(layers, policy.numpy(), value,
                           notes=["Chaque convolution affiche 6 de ses 32 cartes.",
                                  "Les deux sorties partent de la sixième convolution."])

    def save(self, folder):
        torch.save(self.model.state_dict(), Path(folder) / "poids.pt")
        state = self.optimizer.state_dict() if self.optimizer else self.optimizer_state
        if state is not None:
            torch.save(state, Path(folder) / "adam.pt")

    def load(self, folder):
        path = Path(folder) / "poids.pt"
        if not path.exists():
            return False
        self.model.load_state_dict(read_weights(path))
        self.model.eval()
        adam = Path(folder) / "adam.pt"
        self.optimizer_state = read_weights(adam) if adam.exists() else None
        self.optimizer = None
        return True

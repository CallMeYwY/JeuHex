import csv
import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TAILLE = 7
ROUGE, BLEU = 1, -1
VOISINS = [(-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0)]

# ---------- Moteur ----------
def nouveau_plateau():
    return np.zeros((TAILLE, TAILLE), dtype=np.int8)

def coups_legaux(plateau):
    return [(l, c) for l in range(TAILLE) for c in range(TAILLE) if plateau[l, c] == 0]

def a_gagne(plateau, joueur):
    if joueur == ROUGE:
        depart = [(0, c) for c in range(TAILLE) if plateau[0, c] == ROUGE]
        arrivee = lambda l, c: l == TAILLE - 1
    else:
        depart = [(l, 0) for l in range(TAILLE) if plateau[l, 0] == BLEU]
        arrivee = lambda l, c: c == TAILLE - 1
    a_visiter = deque(depart)
    vus = set(depart)
    while a_visiter:
        l, c = a_visiter.popleft()
        if arrivee(l, c):
            return True
        for dl, dc in VOISINS:
            nl, nc = l + dl, c + dc
            if 0 <= nl < TAILLE and 0 <= nc < TAILLE and (nl, nc) not in vus and plateau[nl, nc] == joueur:
                vus.add((nl, nc))
                a_visiter.append((nl, nc))
    return False

def joueur_aleatoire(plateau, joueur):
    return random.choice(coups_legaux(plateau))

def jouer_partie(joueur_rouge, joueur_bleu, ouverture=0):
    plateau = nouveau_plateau()
    joueur = ROUGE
    n = 0
    while True:
        strategie = joueur_rouge if joueur == ROUGE else joueur_bleu
        if n < ouverture:              # premiers coups joués au hasard
            strategie = joueur_aleatoire
        n += 1
        l, c = strategie(plateau, joueur)
        plateau[l, c] = joueur
        if a_gagne(plateau, joueur):
            return joueur
        joueur = -joueur

# ---------- Encodage ----------
def encoder(plateau, joueur):
    x = np.zeros((3, TAILLE, TAILLE), dtype=np.float32)
    x[0] = (plateau == ROUGE)
    x[1] = (plateau == BLEU)
    x[2] = 1.0 if joueur == ROUGE else 0.0
    return torch.from_numpy(x)

# ---------- Modèle ----------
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

    def forward(self, x):
        x = F.relu(self.entree(x))
        for couche in self.couches:
            x = F.relu(couche(x))
        politique = self.tete_politique(x).flatten(1)       # un score par case
        moyenne = x.mean(dim=(2, 3))                         # canaux nombres, quelle que soit la taille
        valeur = torch.tanh(self.tete_valeur(moyenne))
        return politique, valeur.squeeze(1)

class ModeleExistant(nn.Module):
    """ResNet-18 de torchvision, sans poids entraînés, adapté au plateau.
    Attention : sa dernière couche dépend de TAILLE, il ne se transfère pas
    d'une taille de plateau à l'autre."""
    def __init__(self):
        super().__init__()
        from torchvision.models import resnet18
        self.reseau = resnet18(weights=None, num_classes=TAILLE * TAILLE + 1)
        self.reseau.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.reseau.maxpool = nn.Identity()

    def forward(self, x):
        sortie = self.reseau(x)
        return sortie[:, :-1], torch.tanh(sortie[:, -1])

def masquer(scores, plateau):
    occupees = torch.from_numpy((plateau != 0).flatten())
    return scores.masked_fill(occupees, float("-inf"))

def joueur_ia(modele):
    def choisir(plateau, joueur):
        with torch.no_grad():
            scores, _ = modele(encoder(plateau, joueur).unsqueeze(0))
        scores = masquer(scores[0], plateau)
        i = int(scores.argmax())
        return divmod(i, TAILLE)
    return choisir

def joueur_ia_temperature(modele, temperature=0.3):
    """Pour des parties variées (diffusion) : tire le coup au sort selon les scores."""
    def choisir(plateau, joueur):
        with torch.no_grad():
            scores, _ = modele(encoder(plateau, joueur).unsqueeze(0))
        scores = masquer(scores[0], plateau) / temperature
        i = torch.distributions.Categorical(logits=scores).sample()
        return divmod(int(i), TAILLE)
    return choisir

def joueur_ia_valeur(modele):
    """Joue le coup qui laisse l'adversaire dans la pire position selon la tête valeur."""
    def choisir(plateau, joueur):
        meilleur, meilleur_v = None, 2.0
        for (l, c) in coups_legaux(plateau):
            p = plateau.copy()
            p[l, c] = joueur
            if a_gagne(p, joueur):
                return (l, c)
            with torch.no_grad():
                _, v = modele(encoder(p, -joueur).unsqueeze(0))
            if v.item() < meilleur_v:
                meilleur, meilleur_v = (l, c), v.item()
        return meilleur
    return choisir

def exporter_onnx(modele, chemin="hex.onnx"):
    """Pour un jeu écrit dans un autre langage. Un seul fichier pour toutes les tailles."""
    modele.eval()
    exemple = encoder(nouveau_plateau(), ROUGE).unsqueeze(0)
    torch.onnx.export(
        modele, exemple, chemin,
        input_names=["plateau"], output_names=["politique", "valeur"],
        dynamic_axes={"plateau": {2: "n", 3: "n"}, "politique": {1: "cases"}},
        dynamo=False,
    )

# ---------- Données ----------
def charger_parties(chemin):
    parties = []
    with open(chemin) as f:
        for ligne in f:
            gagnant, coups = ligne.strip().split(";")
            gagnant = ROUGE if gagnant == "R" else BLEU
            coups = [tuple(map(int, c.split(","))) for c in coups.split()]
            parties.append((coups, gagnant))
    return parties

def sauver_parties(parties, chemin):
    with open(chemin, "w") as f:
        for coups, gagnant in parties:
            g = "R" if gagnant == ROUGE else "B"
            f.write(g + ";" + " ".join(f"{l},{c}" for l, c in coups) + "\n")

def charger_positions_csv(chemin, limite=None, ignorer_positions_finales=True):
    """CSV : colonnes cell0_0 ... cell6_6 puis winner. Une ligne = une position.
    limite : nombre maximal de lignes lues (None = tout le fichier)."""
    def code(v):  # gère les encodages 0/1/-1, 0/1/2 ou R/B/.
        v = v.strip().upper()
        if v in ("0", "", ".", "EMPTY"):
            return 0
        if v in ("1", "R", "RED", "ROUGE"):
            return ROUGE
        return BLEU  # "-1", "2", "B", "BLUE", "BLEU"

    exemples = []
    with open(chemin, newline="") as f:
        for r in csv.DictReader(f):
            if limite is not None and len(exemples) >= limite:
                break
            r = {k.strip(): v for k, v in r.items()}
            cases = [code(r[f"cell{l}_{c}"]) for l in range(TAILLE) for c in range(TAILLE)]
            plateau = np.array(cases, dtype=np.int8).reshape(TAILLE, TAILLE)
            if ignorer_positions_finales and (a_gagne(plateau, ROUGE) or a_gagne(plateau, BLEU)):
                continue
            gagnant = ROUGE if code(r["winner"]) == ROUGE else BLEU
            # Le fichier fournit une position et le gagnant, sans historique de trait.
            # On étiquette donc la position du point de vue fixe de Rouge.
            joueur = ROUGE
            valeur = 1.0 if joueur == gagnant else -1.0
            exemples.append((encoder(plateau, joueur), valeur))
    return exemples

def diagnostic(exemples):
    """Affiche des statistiques pour détecter un problème d'étiquettes ou de positions finales."""
    from collections import Counter
    nb = [int(e[0][0].sum() + e[0][1].sum()) for e in exemples]
    print("Pierres par plateau : min", min(nb), "| max", max(nb), "| plus fréquents", Counter(nb).most_common(5), flush=True)
    part_pos = sum(e[1] > 0 for e in exemples) / len(exemples)
    print(f"Part des cibles +1 (le joueur au trait gagne) : {part_pos:.1%}", flush=True)
    if part_pos < 0.05 or part_pos > 0.95:
        print("ATTENTION : cibles quasi constantes. Ce sont probablement des positions FINALES "
              "(le joueur au trait est presque toujours le perdant), ou le gagnant/premier joueur est inversé. "
              "Le modèle n'apprendra rien d'utile.", flush=True)

def joueur_monte_carlo(nb_simulations=20):
    def choisir(plateau, joueur):
        meilleur, meilleur_score = None, -1
        for coup in coups_legaux(plateau):
            victoires = 0
            for _ in range(nb_simulations):
                p = plateau.copy()
                p[coup] = joueur
                vides = coups_legaux(p)
                random.shuffle(vides)
                j = -joueur
                for case in vides:
                    p[case] = j
                    j = -j
                if a_gagne(p, joueur):
                    victoires += 1
            if victoires > meilleur_score:
                meilleur, meilleur_score = coup, victoires
        return meilleur
    return choisir

def generer_partie(strategie):
    plateau = nouveau_plateau()
    joueur = ROUGE
    coups = []
    while True:
        coup = strategie(plateau, joueur)
        plateau[coup] = joueur
        coups.append(coup)
        if a_gagne(plateau, joueur):
            return coups, joueur
        joueur = -joueur

def partie_vers_exemples(coups, gagnant):
    exemples = []
    plateau = nouveau_plateau()
    joueur = ROUGE
    for (l, c) in coups:
        x = encoder(plateau, joueur)
        cible_coup = l * TAILLE + c
        cible_valeur = 1.0 if joueur == gagnant else -1.0
        exemples.append((x, cible_coup, cible_valeur))
        plateau[l, c] = joueur
        joueur = -joueur
    return exemples

# ---------- Entraînement ----------
def entrainer_supervise(modele, exemples, epoques=10, taille_lot=64):
    """Pour des parties avec coups (politique + valeur)."""
    optimiseur = torch.optim.Adam(modele.parameters(), lr=1e-3)
    for epoque in range(epoques):
        random.shuffle(exemples)
        total = 0.0
        for i in range(0, len(exemples), taille_lot):
            lot = exemples[i:i + taille_lot]
            x_liste, coup_liste, valeur_liste = [], [], []
            for entree, coup, valeur in lot:
                lignes, colonnes = divmod(coup, TAILLE)
                variations = (
                    (entree, coup),
                    (torch.flip(entree, [1]), (TAILLE - 1 - lignes) * TAILLE + colonnes),
                    (torch.flip(entree, [2]), lignes * TAILLE + (TAILLE - 1 - colonnes)),
                    (torch.flip(entree, [1, 2]), (TAILLE - 1 - lignes) * TAILLE + (TAILLE - 1 - colonnes)),
                )
                for x_varie, coup_varie in variations:
                    x_liste.append(x_varie)
                    coup_liste.append(coup_varie)
                    valeur_liste.append(valeur)
            x = torch.stack(x_liste)
            coups = torch.tensor(coup_liste)
            valeurs = torch.tensor(valeur_liste, dtype=torch.float32)
            pred_pol, pred_val = modele(x)
            perte = F.cross_entropy(pred_pol, coups) + F.mse_loss(pred_val, valeurs)
            optimiseur.zero_grad()
            perte.backward()
            optimiseur.step()
            total += perte.item() * len(lot)
        print(f"Époque {epoque + 1} : perte moyenne = {total / len(exemples):.3f}")

def entrainer_valeur(modele, exemples, epoques=10, taille_lot=64):
    """Pour des positions + gagnant (CSV) : entraîne uniquement la tête valeur."""
    optimiseur = torch.optim.Adam(modele.parameters(), lr=1e-3)
    for epoque in range(epoques):
        random.shuffle(exemples)
        total = 0.0
        for i in range(0, len(exemples), taille_lot):
            lot = exemples[i:i + taille_lot]
            x_liste, valeur_liste = [], []
            for entree, valeur in lot:
                for x_varie in (
                    entree,
                    torch.flip(entree, [1]),
                    torch.flip(entree, [2]),
                    torch.flip(entree, [1, 2]),
                ):
                    x_liste.append(x_varie)
                    valeur_liste.append(valeur)
            x = torch.stack(x_liste)
            valeurs = torch.tensor(valeur_liste, dtype=torch.float32)
            _, pred_val = modele(x)
            perte = F.mse_loss(pred_val, valeurs)
            optimiseur.zero_grad()
            perte.backward()
            optimiseur.step()
            total += perte.item() * len(lot)
        print(f"Époque {epoque + 1} : perte valeur = {total / len(exemples):.3f}", flush=True)

def precision_valeur(modele, exemples):
    """Part des positions où la tête valeur prédit le bon gagnant."""
    with torch.no_grad():
        x = torch.stack([e[0] for e in exemples])
        cible = torch.tensor([e[1] for e in exemples])
        _, pred = modele(x)
    return ((pred > 0) == (cible > 0)).float().mean().item()

def taux_victoire(strategie_a, strategie_b, nb_parties=100, ouverture=2):
    victoires = 0
    for i in range(nb_parties):
        if i % 2 == 0:
            victoires += jouer_partie(strategie_a, strategie_b, ouverture) == ROUGE
        else:
            victoires += jouer_partie(strategie_b, strategie_a, ouverture) == BLEU
    return victoires / nb_parties

def partie_auto_jeu(modele):
    plateau = nouveau_plateau()
    joueur = ROUGE
    historique = {ROUGE: [], BLEU: []}
    while True:
        scores, valeur = modele(encoder(plateau, joueur).unsqueeze(0))
        scores = masquer(scores[0], plateau)
        loi = torch.distributions.Categorical(logits=scores)
        i = loi.sample()
        historique[joueur].append((loi.log_prob(i), loi.entropy(), valeur.squeeze()))
        plateau[divmod(int(i), TAILLE)] = joueur
        if a_gagne(plateau, joueur):
            return historique, joueur
        joueur = -joueur

def entrainer_renforcement(modele, nb_parties=1000, lr=1e-4, taille_lot=32):
    optimiseur = torch.optim.Adam(modele.parameters(), lr=lr)
    for debut in range(0, nb_parties, taille_lot):
        lot_historiques = []
        nombre = min(taille_lot, nb_parties - debut)
        for _ in range(nombre):
            lot_historiques.append(partie_auto_jeu(modele))

        politiques, valeurs, cibles, entropies = [], [], [], []
        for historique, gagnant in lot_historiques:
            for joueur, pas in historique.items():
                recompense = 1.0 if joueur == gagnant else -1.0
                for log_prob, entropie, valeur in pas:
                    politiques.append(log_prob)
                    valeurs.append(valeur)
                    cibles.append(torch.tensor(recompense, dtype=torch.float32))
                    entropies.append(entropie)

        if not politiques:
            continue

        valeurs_tensor = torch.stack(valeurs)
        cibles_tensor = torch.stack(cibles)
        avantages = cibles_tensor - valeurs_tensor.detach()
        avantages = (avantages - avantages.mean()) / (avantages.std(unbiased=False) + 1e-8)
        perte_politique = -torch.stack([
            log_prob * avantage
            for log_prob, avantage in zip(politiques, avantages)
        ]).mean()
        perte_valeur = F.mse_loss(valeurs_tensor, cibles_tensor)
        perte_entropie = torch.stack(entropies).mean()
        perte = perte_politique + 0.5 * perte_valeur - 0.01 * perte_entropie

        optimiseur.zero_grad()
        perte.backward()
        torch.nn.utils.clip_grad_norm_(modele.parameters(), max_norm=1.0)
        optimiseur.step()
        n = min(debut + taille_lot, nb_parties)
        if n % 200 == 0 or n == nb_parties:
            print(f"Partie {n} : {taux_victoire(joueur_ia(modele), joueur_aleatoire, 50):.0%} contre l'aléatoire", flush=True)

# ---------- Programme principal ----------
if __name__ == "__main__":
    import copy
    from pathlib import Path

    DOSSIER_SCRIPT = Path(__file__).resolve().parent
    CHEMIN_CSV = DOSSIER_SCRIPT / "parties.csv"
    LIMITE = 100000          # commencer ici ; mettre None pour tout le million
    EPOQUES = 5
    NB_TEST = 10000          # positions mises de côté pour mesurer la précision
    PASSER_EN_11X11 = False   # mettre True pour l'étape 2

    random.seed(0)
    torch.manual_seed(0)

    # ===== Étape 1 : plateau 7x7 =====
    TAILLE = 7

    exemples = charger_positions_csv(CHEMIN_CSV, limite=LIMITE)
    random.shuffle(exemples)
    test = exemples[-NB_TEST:]
    exemples = exemples[:-NB_TEST]
    print(len(exemples), "positions d'entraînement,", len(test), "de test", flush=True)
    diagnostic(exemples)

    modele = HexNet()
    chemin_modele = DOSSIER_SCRIPT / "hex_7x7.pt"
    chemin_supervise = DOSSIER_SCRIPT / "hex_7x7_supervise.pt"
    chemin_reprise = chemin_modele if chemin_modele.exists() else chemin_supervise
    if chemin_reprise.exists():
        modele.load_state_dict(torch.load(
            chemin_reprise, map_location="cpu", weights_only=True
        ))
        print(f"Reprise depuis {chemin_reprise.name}", flush=True)
    else:
        print("Aucun modèle précédent : entraînement depuis zéro.", flush=True)
    print("Précision avant entraînement (~50 % attendu) :", precision_valeur(modele, test), flush=True)

    # Supervisé : tête valeur uniquement (le CSV ne contient pas les coups)
    modele.train()
    entrainer_valeur(modele, exemples, epoques=EPOQUES)
    modele.eval()
    print("Précision sur positions de test :", precision_valeur(modele, test), flush=True)
    print("Valeur seule, 1 coup d'avance :",
          taux_victoire(joueur_ia_valeur(modele), joueur_aleatoire), "contre l'aléatoire", flush=True)
    torch.save(modele.state_dict(), chemin_supervise)

    # Renforcement : entraîne la tête politique
    print("Avant renforcement :", taux_victoire(joueur_ia(modele), joueur_aleatoire), "contre l'aléatoire", flush=True)
    ancien = copy.deepcopy(modele)
    modele.train()
    entrainer_renforcement(modele, nb_parties=1000)
    modele.eval()
    print("7x7 renforcé contre supervisé :", taux_victoire(joueur_ia(modele), joueur_ia(ancien), 200), flush=True)
    torch.save(modele.state_dict(), chemin_modele)

    # ===== Étape 2 : on passe en 11x11 avec les mêmes poids =====
    if PASSER_EN_11X11:
        TAILLE = 11
        modele = HexNet()
        modele.load_state_dict(torch.load(chemin_modele, map_location="cpu", weights_only=True))
        neuf = HexNet()
        print("11x11 transféré contre réseau neuf :", taux_victoire(joueur_ia(modele), joueur_ia(neuf), 200), flush=True)

        ancien = copy.deepcopy(modele)
        modele.train()
        entrainer_renforcement(modele, nb_parties=1000)
        modele.eval()
        print("11x11 renforcé contre transféré :", taux_victoire(joueur_ia(modele), joueur_ia(ancien), 200), flush=True)
        torch.save(modele.state_dict(), DOSSIER_SCRIPT / "hex_11x11.pt")
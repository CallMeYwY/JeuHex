"""Utilise le profil HexNet du trainer, chargé une fois par partie ou tournoi."""


class HexNetPlayer:
    def __init__(self, player):
        self.player = player
        self.brain = None
        self.personal = False

    def __call__(self, game):
        # Le jeu à règles ne charge ni NumPy ni PyTorch.
        from hextrainer import registry
        from hextrainer.api import Observation

        if self.brain is None:
            brain = registry.create(registry.HEXNET, game.size)
            self.personal = registry.load_checkpoint(brain, registry.HEXNET, game.size, self.player)
            self.brain = brain
        decision = self.brain.act(Observation.from_game(game))
        legal = game.legal_moves()
        top = sorted(((float(decision.policy[cell]), cell) for cell in legal),
                     reverse=True, key=lambda pair: pair[0])[:5]
        trace = {"neural": True, "personal": self.personal, "value": decision.value,
                 "top": top, "tested": len(legal)}
        return decision.move, trace

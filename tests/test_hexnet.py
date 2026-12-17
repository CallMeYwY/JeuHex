"""Intégration du même HexNet entre apprentissage, sauvegarde et jeu."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from hexgame.ai import choose_action, trace_decision
from hexgame.engine import HexGame
from hexgame.hexnet import HexNet
from hexgame.neural import HexNetPlayer
from hextrainer import registry
from hextrainer.api import Observation, is_legal
from hextrainer.session import Session, TrainConfig
from reseaux.hexnet import Reseau, encode
from tests.test_trainer import TempCheckpoints


class HexNetTests(TempCheckpoints, unittest.TestCase):
    def test_architecture_encoding_and_legal_moves(self):
        self.assertIn("hexnet", registry.discover())
        net = Reseau(7)
        self.assertIsInstance(net.model, HexNet)
        self.assertEqual(len(net.model.couches), 5)
        for size in (3, 5, 7, 9, 11, 25):
            game = HexGame(size)
            game.play(1, 0)
            game.swap()
            game.play(0, 1)
            for color in (1, 2):
                game.turn = color
                obs = Observation.from_game(game)
                x = encode(obs)
                self.assertEqual(x[0, 1, 0], 1)
                self.assertEqual(x[1, 0, 1], 1)
                self.assertTrue(np.all(x[2] == (color == 1)))
                decision = net.act(obs)
                self.assertTrue(is_legal(decision.move, obs))
                self.assertAlmostEqual(float(decision.policy.sum()), 1, places=5)
                self.assertTrue(np.all(decision.policy[~obs.legal] == 0))
                self.assertLessEqual(abs(decision.value), 1)
                explanation = net.explain(obs)
                np.testing.assert_allclose(explanation.policy, decision.policy)
                self.assertEqual(explanation.layers[-1].source, "Conv. 6")
                self.assertEqual(len(explanation.layers), 9)

    def test_identical_untrained_start_and_isolated_local_saves(self):
        state = torch.random.get_rng_state()
        common = Reseau(5)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(HexNetPlayer("user1")(HexGame(5)), HexNetPlayer("user2")(HexGame(5)))
        config = TrainConfig("hexnet", size=5, player="user2", eval_every=0)
        session = Session(config)
        self.assertFalse(session.loaded)
        self.assertFalse(session.folder.exists())
        self.assertIsNone(session.brain.optimizer)
        for initial, actual in zip(common.model.parameters(), session.brain.model.parameters()):
            self.assertTrue(torch.equal(initial, actual))

        # Signature artificielle pour tester le chargement du bon profil sans entraînement.
        with torch.no_grad():
            session.brain.model.tete_valeur.bias.fill_(0.85)
        registry.save_checkpoint(session.brain, "hexnet", 5, {"journal.json": '{"parties": 8}'},
                                 player="user2")
        game = HexGame(5)
        player = HexNetPlayer("user2")
        move, trace = player(game)
        self.assertTrue(trace["personal"])
        expected = session.brain.act(Observation.from_game(game))
        self.assertEqual(move, expected.move)
        self.assertAlmostEqual(trace["value"], expected.value)
        self.assertEqual(game.moves, [])
        for name, size in (("user1", 5), ("user3", 5), ("user4", 5), ("user2", 7)):
            fresh = HexNetPlayer(name)
            self.assertFalse(fresh(HexGame(size))[1]["personal"])
            self.assertTrue(torch.equal(fresh.brain.model.tete_valeur.bias,
                                        common.model.tete_valeur.bias))
        resumed = Session(config)
        self.assertTrue(resumed.loaded)
        self.assertEqual(resumed.base_games, 8)
        self.assertTrue(torch.equal(resumed.brain.model.tete_valeur.bias,
                                    session.brain.model.tete_valeur.bias))

    def test_no_training_or_save_on_startup_or_when_playing(self):
        config = TrainConfig("hexnet", size=5, player="user3", eval_every=0)
        with patch.object(Reseau, "learn", side_effect=AssertionError):
            session = Session(config)
            session.stop()
            session.run()
            HexNetPlayer("user3")(HexGame(5))
            self.assertFalse(session.folder.exists())

    def test_unavailable_network_never_substitutes_rules(self):
        game = HexGame(5)
        with patch.object(registry, "create", side_effect=ImportError):
            action, trace = trace_decision(choose_action, game)
            self.assertIn(action, game.legal_moves())
            self.assertEqual(trace["selected"], "paths")
            self.assertEqual(len(trace["top"]), 5)
            with self.assertRaises(ImportError):
                HexNetPlayer("user1")(game)
        with self.assertRaises(ValueError):
            registry.checkpoint_dir("hexnet", 5, "../invalid")


if __name__ == "__main__":
    unittest.main()

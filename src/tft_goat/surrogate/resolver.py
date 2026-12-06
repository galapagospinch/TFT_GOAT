"""NeuralResolver : combat resolu par le CombatNet appris. Implemente CombatResolver."""

from __future__ import annotations

import numpy as np
import torch

from ..data.models import SetContent
from ..env.combat import CombatResult
from ..env.encoding import Encoder
from ..env.state import BoardUnit
from .featurize import batch_boards
from .net import CombatNet


class NeuralResolver:
    """Drop-in pour HeuristicResolver : meme interface, combat predit par le reseau."""

    def __init__(self, net: CombatNet, encoder: Encoder, device: str = "cpu"):
        self.net = net.to(device).eval()
        self.encoder = encoder
        self.device = device

    @torch.no_grad()
    def resolve(
        self,
        board_a: list[BoardUnit],
        board_b: list[BoardUnit],
        set_content: SetContent,
        rng: np.random.Generator,
        augments_a: tuple[str, ...] = (),
        augments_b: tuple[str, ...] = (),
    ) -> CombatResult:
        a = batch_boards([board_a], self.encoder, self.device)
        b = batch_boards([board_b], self.encoder, self.device)
        p_a = float(self.net.win_prob(a, b).item())
        winner = 0 if rng.random() < p_a else 1
        win_board = board_a if winner == 0 else board_b
        margin = abs(p_a - 0.5) * 2  # 0 (serre) .. 1 (ecrasant)
        survivors = max(1, round(len(win_board) * margin)) if win_board else 0
        return CombatResult(winner=winner, survivors=survivors)


class NeuralResolverV2:
    """Drop-in CombatResolver adossé à CombatNetV2 (unités + objets réels + augments).

    - boards vides : même règle que le moteur (pas d'appel réseau) ;
    - vainqueur ~ Bernoulli(P(A gagne)) (le moteur est lui-même stochastique) ;
    - survivants = fraction prédite par la tête auxiliaire du vainqueur × taille de son board
      (=> dégâts joueur cohérents avec la formule du moteur, 1 dégât/unité survivante).
    """

    def __init__(self, net, featurizer, device: str = "cpu", jit: bool = True):
        self.net = net.to(device).eval()
        self.fz = featurizer
        self.device = device
        self.jit = jit
        self._fwd = None  # forward (TorchScript figé si jit), construit au 1er appel

    def _forward(self, a, b):
        if self._fwd is None:
            self._fwd = self.net
            if self.jit:
                try:
                    from .net_v2 import trace_for_inference

                    self._fwd = trace_for_inference(self.net, a, b)
                except Exception:  # pragma: no cover - repli eager si le tracing échoue
                    self._fwd = self.net
        return self._fwd(a, b)

    @torch.inference_mode()
    def resolve(
        self,
        board_a: list[BoardUnit],
        board_b: list[BoardUnit],
        set_content: SetContent,
        rng: np.random.Generator,
        augments_a: tuple[str, ...] = (),
        augments_b: tuple[str, ...] = (),
    ) -> CombatResult:
        if not board_a and not board_b:
            return CombatResult(winner=0, survivors=0)
        if not board_a:
            return CombatResult(winner=1, survivors=len(board_b))
        if not board_b:
            return CombatResult(winner=0, survivors=len(board_a))
        a = self.fz.batch([board_a], [tuple(augments_a)], self.device)
        b = self.fz.batch([board_b], [tuple(augments_b)], self.device)
        logit, aux_a, aux_b = self._forward(a, b)
        p_a = float(torch.sigmoid(logit)[0])
        winner = 0 if rng.random() < p_a else 1
        n_win = len(board_a) if winner == 0 else len(board_b)
        frac = float((aux_a if winner == 0 else aux_b)[0, 0])
        survivors = int(min(n_win, max(1, round(frac * n_win))))
        return CombatResult(winner=winner, survivors=survivors)


def load_resolver(path: str, set_content: SetContent, encoder: Encoder | None = None,
                  device: str = "cpu"):
    """Checkpoint CombatNet (v1) ou CombatNetV2 (clé `version` = 2) -> resolver prêt à l'emploi."""
    ck = torch.load(path, weights_only=False, map_location=device)
    if ck.get("version") == 2:
        from .featurize_v2 import BoardFeaturizer, Vocab
        from .net_v2 import CombatNetV2

        net = CombatNetV2(**ck["hparams"])
        net.load_state_dict(ck["state_dict"])
        return NeuralResolverV2(net, BoardFeaturizer(set_content, Vocab.from_dict(ck["vocab"])), device)
    net = CombatNet(ck["n_champ"], ck["n_trait"])
    net.load_state_dict(ck["state_dict"])
    return NeuralResolver(net, encoder or Encoder(set_content), device)

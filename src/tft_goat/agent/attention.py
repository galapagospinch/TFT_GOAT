"""Encodeur d'état à attention (entités/tokens) + acteur-critique à tête « pointeur ».

Au lieu d'aplatir/moyenner l'observation (cf. `network.ActorCritic`), chaque entité devient un
token : 1 token [CLS], 1 token global (scalaires + Realm of the Gods), 10 tokens board,
9 tokens banc, 5 tokens shop, 1 token par trait, 7 tokens adversaires. Un Transformer Encoder
(Multi-Head Self-Attention, pre-LN) mélange ces tokens, ce qui permet de capter les
interactions board/banc/shop (doublons vers 2★/3★, traits partagés, breakpoints proches).

Tête de politique factorisée, alignée sur la sémantique de l'espace d'actions (env/actions.py) :
  - BUY_SHOP_i          <- token shop i
  - SELL_BENCH_i        <- token banc i
  - FIELD_BENCH_i       <- token banc i
  - BENCH_BOARD_i       <- token board i (i < 9)
  - PASS/REROLL/BUY_XP/EQUIP/PICK_AUGMENT_*/PICK_GOD_*/REROLL_AUGMENT <- token [CLS]
Le masquage des actions illégales est appliqué sur le vecteur de 43 logits final, exactement
comme pour le MLP : interface (forward/act/act_greedy/evaluate_actions) identique.

Les slots vides (champion idx 0) sont exclus de l'attention (key_padding_mask) ; [CLS] et le
token global sont toujours présents, donc aucune ligne n'est entièrement masquée.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Categorical

from ..env.actions import (
    BENCH_BOARD_START,
    BUY_SHOP_START,
    FIELD_BENCH_START,
    NUM_ACTIONS,
    SELL_BENCH_START,
)
from ..env.economy import BENCH_CAP, SHOP_SIZE
from ..env.encoding import GOD_FEATS, MAX_BOARD, MAX_OPP, N_SCALARS

NEG_INF = -1e9
_BENCH_ACTION_SLOTS = 9  # actions.py::_BENCH_SLOTS

# types de tokens (embedding de type)
T_CLS, T_GLOBAL, T_BOARD, T_BENCH, T_SHOP, T_TRAIT, T_OPP = range(7)

# indices des actions « globales » prédites depuis [CLS] (tout sauf les actions par slot)
_SLOT_ACTIONS = (
    set(range(BUY_SHOP_START, BUY_SHOP_START + SHOP_SIZE))
    | set(range(SELL_BENCH_START, SELL_BENCH_START + _BENCH_ACTION_SLOTS))
    | set(range(FIELD_BENCH_START, FIELD_BENCH_START + _BENCH_ACTION_SLOTS))
    | set(range(BENCH_BOARD_START, BENCH_BOARD_START + _BENCH_ACTION_SLOTS))
)
GLOBAL_ACTIONS = tuple(a for a in range(NUM_ACTIONS) if a not in _SLOT_ACTIONS)


class AttentionStateEncoder(nn.Module):
    """Observation Dict -> (tokens contextualisés (B, T, d), masque de padding (B, T))."""

    def __init__(
        self,
        n_champ: int,
        n_trait: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        ff_mult: int = 2,
        dropout: float = 0.0,
        champ_traits: torch.Tensor | None = None,
        champ_cost: torch.Tensor | None = None,
    ):
        super().__init__()
        self.n_champ = n_champ
        self.n_trait = n_trait
        self.d_model = d_model

        self.register_buffer(
            "scalar_scale",
            torch.tensor([50.0, 10.0, 100.0, 100.0, 10.0, 50.0, 10.0, 10.0, 1.0, 1.0]),
        )
        self.register_buffer("opp_scale", torch.tensor([100.0, 10.0, 10.0]))
        # connaissance statique optionnelle : traits (multi-hot) et coût de chaque champion.
        # Ligne 0 = slot vide. Permet au réseau de généraliser les synergies par trait.
        if champ_traits is None:
            champ_traits = torch.zeros(n_champ + 1, n_trait)
        if champ_cost is None:
            champ_cost = torch.zeros(n_champ + 1)
        self.register_buffer("champ_traits", champ_traits.float().clone())
        self.register_buffer("champ_cost", champ_cost.float().clone() / 5.0)

        self.champ_embed = nn.Embedding(n_champ + 1, d_model)
        self.star_embed = nn.Embedding(4, d_model)  # 0 = vide, 1..3 étoiles
        self.type_embed = nn.Embedding(7, d_model)
        self.board_pos = nn.Parameter(torch.zeros(MAX_BOARD, d_model))
        self.bench_pos = nn.Parameter(torch.zeros(BENCH_CAP, d_model))
        self.shop_pos = nn.Parameter(torch.zeros(SHOP_SIZE, d_model))
        self.opp_pos = nn.Parameter(torch.zeros(MAX_OPP, d_model))
        self.trait_embed = nn.Embedding(max(n_trait, 1), d_model)
        nn.init.normal_(self.board_pos, std=0.02)
        nn.init.normal_(self.bench_pos, std=0.02)
        nn.init.normal_(self.shop_pos, std=0.02)
        nn.init.normal_(self.opp_pos, std=0.02)

        # features continues d'une unité : items, coût, traits (multi-hot)
        self.unit_proj = nn.Linear(2 + n_trait, d_model)
        self.trait_val = nn.Linear(1, d_model)
        self.global_proj = nn.Linear(N_SCALARS + GOD_FEATS, d_model)
        self.opp_proj = nn.Linear(3, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * ff_mult,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)

        # offsets des groupes de tokens dans la séquence
        self.off_board = 2
        self.off_bench = self.off_board + MAX_BOARD
        self.off_shop = self.off_bench + BENCH_CAP
        self.off_trait = self.off_shop + SHOP_SIZE
        self.off_opp = self.off_trait + n_trait
        self.n_tokens = self.off_opp + MAX_OPP

    def _idx(self, t: torch.Tensor) -> torch.Tensor:
        return t.long().clamp(0, self.n_champ)

    def _unit_tokens(self, units: torch.Tensor, pos: torch.Tensor, ttype: int) -> torch.Tensor:
        idx = self._idx(units[..., 0])  # (B, n)
        star = units[..., 1].long().clamp(0, 3)
        items = units[..., 2:3] / 3.0
        cont = torch.cat([items, self.champ_cost[idx].unsqueeze(-1), self.champ_traits[idx]], -1)
        tok = self.champ_embed(idx) + self.star_embed(star) + self.unit_proj(cont)
        return tok + pos + self.type_embed.weight[ttype]

    def forward(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        B = obs["scalars"].shape[0]
        dev = obs["scalars"].device

        glob_in = torch.cat([obs["scalars"] / self.scalar_scale, obs["gods"]], dim=-1)
        glob = (self.global_proj(glob_in) + self.type_embed.weight[T_GLOBAL]).unsqueeze(1)
        cls = self.cls.expand(B, -1, -1) + self.type_embed.weight[T_CLS]

        board = self._unit_tokens(obs["board"], self.board_pos, T_BOARD)
        bench = self._unit_tokens(obs["bench"], self.bench_pos, T_BENCH)
        shop_idx = self._idx(obs["shop"])
        shop_cont = torch.cat(
            [torch.zeros_like(obs["shop"]).unsqueeze(-1),
             self.champ_cost[shop_idx].unsqueeze(-1), self.champ_traits[shop_idx]], -1
        )
        shop = (self.champ_embed(shop_idx) + self.unit_proj(shop_cont) + self.shop_pos
                + self.type_embed.weight[T_SHOP])

        tv = obs["traits"].unsqueeze(-1) / 3.0  # (B, n_trait, 1)
        traits = (self.trait_embed.weight[: self.n_trait].unsqueeze(0) + self.trait_val(tv)
                  + self.type_embed.weight[T_TRAIT])
        opp = (self.opp_proj(obs["opponents"] / self.opp_scale) + self.opp_pos
               + self.type_embed.weight[T_OPP])

        tokens = torch.cat([cls, glob, board, bench, shop, traits, opp], dim=1)

        # padding : slots vides (board/banc/shop) et traits inactifs exclus de l'attention
        always = torch.zeros(B, 2, dtype=torch.bool, device=dev)
        pad = torch.cat(
            [
                always,
                obs["board"][..., 0] <= 0,
                obs["bench"][..., 0] <= 0,
                obs["shop"] <= 0,
                obs["traits"] <= 0,
                torch.zeros(B, MAX_OPP, dtype=torch.bool, device=dev),
            ],
            dim=1,
        )
        h = self.transformer(tokens, src_key_padding_mask=pad)
        return self.norm(h), pad


class AttentionActorCritic(nn.Module):
    """Acteur-critique sur `AttentionStateEncoder`, même interface que `ActorCritic`."""

    encoder_type = "attention"

    def __init__(
        self,
        n_champ: int,
        n_trait: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        ff_mult: int = 2,
        dropout: float = 0.0,
        champ_traits: torch.Tensor | None = None,
        champ_cost: torch.Tensor | None = None,
    ):
        super().__init__()
        self.encoder = AttentionStateEncoder(
            n_champ, n_trait, d_model, n_heads, n_layers, ff_mult, dropout,
            champ_traits, champ_cost,
        )
        d = d_model
        # résumé : [CLS] + moyenne masquée des tokens présents
        self.summary = nn.Sequential(nn.Linear(2 * d, d), nn.GELU())
        self.global_head = nn.Linear(d, len(GLOBAL_ACTIONS))
        self.shop_head = nn.Linear(2 * d, 1)  # token + résumé
        self.bench_head = nn.Linear(2 * d, 2)  # (sell, field)
        self.board_head = nn.Linear(2 * d, 1)  # bench_board
        self.value_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.register_buffer("global_actions", torch.tensor(GLOBAL_ACTIONS, dtype=torch.long))
        # init conservatrice des sorties (politique initiale ~ uniforme sur les légaux)
        for head in (self.global_head, self.shop_head, self.bench_head, self.board_head):
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.zeros_(head.bias)

    def _heads(self, obs) -> tuple[torch.Tensor, torch.Tensor]:
        enc = self.encoder
        h, pad = enc(obs)
        B = h.shape[0]
        present = (~pad).float().unsqueeze(-1)
        mean = (h * present).sum(1) / present.sum(1).clamp(min=1.0)
        s = self.summary(torch.cat([h[:, 0], mean], dim=-1))  # (B, d)

        def with_s(tok: torch.Tensor) -> torch.Tensor:
            return torch.cat([tok, s.unsqueeze(1).expand(-1, tok.shape[1], -1)], dim=-1)

        logits = h.new_zeros(B, NUM_ACTIONS)
        logits[:, self.global_actions] = self.global_head(s)
        shop_tok = h[:, enc.off_shop : enc.off_shop + SHOP_SIZE]
        logits[:, BUY_SHOP_START : BUY_SHOP_START + SHOP_SIZE] = self.shop_head(with_s(shop_tok)).squeeze(-1)
        bench_tok = h[:, enc.off_bench : enc.off_bench + _BENCH_ACTION_SLOTS]
        bl = self.bench_head(with_s(bench_tok))
        logits[:, SELL_BENCH_START : SELL_BENCH_START + _BENCH_ACTION_SLOTS] = bl[..., 0]
        logits[:, FIELD_BENCH_START : FIELD_BENCH_START + _BENCH_ACTION_SLOTS] = bl[..., 1]
        board_tok = h[:, enc.off_board : enc.off_board + _BENCH_ACTION_SLOTS]
        logits[:, BENCH_BOARD_START : BENCH_BOARD_START + _BENCH_ACTION_SLOTS] = (
            self.board_head(with_s(board_tok)).squeeze(-1)
        )
        value = self.value_head(s).squeeze(-1)
        return logits, value

    def forward(self, obs, mask) -> tuple[torch.Tensor, torch.Tensor]:
        logits, value = self._heads(obs)
        return logits.masked_fill(~mask, NEG_INF), value

    def act(self, obs, mask):
        logits, value = self.forward(obs, mask)
        dist = Categorical(logits=logits)
        action = dist.sample()
        return action, dist.log_prob(action), value

    @torch.no_grad()
    def act_greedy(self, obs, mask) -> torch.Tensor:
        logits, _ = self.forward(obs, mask)
        return logits.argmax(dim=-1)

    def evaluate_actions(self, obs, mask, actions):
        logits, value = self.forward(obs, mask)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), value


def champion_tables(encoder, set_content) -> tuple[torch.Tensor, torch.Tensor]:
    """Tables statiques (n_champ+1, n_trait) multi-hot des traits et (n_champ+1,) des coûts,
    alignées sur les index de `env.encoding.Encoder` (ligne 0 = vide)."""
    traits = torch.zeros(encoder.n_champ + 1, encoder.n_trait)
    cost = torch.zeros(encoder.n_champ + 1)
    for api, idx in encoder.champ_index.items():
        ch = set_content.champions[api]
        cost[idx] = float(ch.cost)
        for t in ch.traits:
            ti = encoder.trait_index.get(t)
            if ti is not None:
                traits[idx, ti] = 1.0
    return traits, cost

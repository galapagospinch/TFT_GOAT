"""CombatNetV2 : encodeur d'ensemble (self-attention) + cross-attention A<->B.

  token unité = emb(champion) + emb(étoiles) + Σ emb(objets) + proj(stats réelles, nb objets)
                + Σ_traits emb(trait) · palier actif
  token board = proj(paliers de traits, nb unités) + Σ emb(augments)          (type « CLS »)
  -> L couches de self-attention intra-board (invariance par permutation = DeepSets attentif)
  -> C couches de cross-attention : les unités de A lisent celles de B (poids partagés)
  -> pooling (CLS + moyenne + max masqués) -> h(A | B)

Tête de victoire ANTI-SYMÉTRIQUE par construction : logit(A,B) = g(hA,hB) − g(hB,hA)
=> P(A bat B) = 1 − P(B bat A) exactement (pas de biais de siège).
Têtes auxiliaires (labels moteur) : pour chaque côté, fraction de survivants et de PV restants
(=> dégâts joueur attendus = survivants du vainqueur, formule TFT réelle du moteur).
"""

from __future__ import annotations

import torch
from torch import nn

from .featurize_v2 import N_NUM


class _Block(nn.Module):
    """Bloc pre-norm : attention (self ou cross) + FFN."""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.nkv = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))

    def forward(self, x, kv, kv_pad):
        q = self.n1(x)
        k = self.nkv(kv)
        x = x + self.attn(q, k, k, key_padding_mask=kv_pad, need_weights=False)[0]
        return x + self.ff(self.n2(x))


class CombatNetV2(nn.Module):
    def __init__(self, n_champ: int, n_item: int, n_aug: int, n_trait: int, d: int = 96,
                 heads: int = 4, self_layers: int = 2, cross_layers: int = 2, dropout: float = 0.05):
        super().__init__()
        self.hparams = dict(n_champ=n_champ, n_item=n_item, n_aug=n_aug, n_trait=n_trait, d=d,
                            heads=heads, self_layers=self_layers, cross_layers=cross_layers,
                            dropout=dropout)
        self.champ = nn.Embedding(n_champ + 1, d, padding_idx=0)
        self.star = nn.Embedding(4, d)
        self.item = nn.Embedding(n_item + 1, d, padding_idx=0)
        self.trait = nn.Embedding(n_trait + 1, d, padding_idx=0)
        self.aug = nn.Embedding(n_aug + 1, d, padding_idx=0)
        self.num = nn.Sequential(nn.Linear(N_NUM + 1, d), nn.GELU(), nn.Linear(d, d))
        self.board = nn.Sequential(nn.Linear(n_trait + 1, d), nn.GELU(), nn.Linear(d, d))
        self.cls = nn.Parameter(torch.zeros(d))
        self.self_blocks = nn.ModuleList(_Block(d, heads, dropout) for _ in range(self_layers))
        self.cross_blocks = nn.ModuleList(_Block(d, heads, dropout) for _ in range(cross_layers))
        self.out_norm = nn.LayerNorm(d)
        self.g = nn.Sequential(nn.Linear(6 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 1))
        # aux : [fraction survivants, fraction PV restants] du côté encodé
        self.aux = nn.Sequential(nn.Linear(6 * d, d), nn.GELU(), nn.Linear(d, 2))

    # ------------------------------------------------------------------ encodage
    def tokens(self, f: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """-> (B, 1+U, d) tokens [CLS, unités] et masque de padding (True = vide)."""
        x = self.champ(f["champ"]) + self.star(f["star"]) + self.item(f["items"]).sum(2)
        x = x + self.num(torch.cat([f["num"], f["generic"].unsqueeze(-1) / 3.0], -1))
        x = x + (self.trait(f["utrait"]) * f["utier"].unsqueeze(-1)).sum(2)
        board = self.board(torch.cat([f["tvec"], f["n_units"].unsqueeze(-1) / 10.0], -1))
        board = board + self.aug(f["aug"]).sum(1) + self.cls
        x = torch.cat([board.unsqueeze(1), x], 1)
        pad = torch.cat([torch.zeros_like(f["mask"][:, :1]), ~f["mask"]], 1)
        for blk in self.self_blocks:
            x = blk(x, x, pad)
        return x, pad

    def _pool(self, x, pad):
        x = self.out_norm(x)
        valid = (~pad[:, 1:]).unsqueeze(-1).float()
        u = x[:, 1:]
        mean = (u * valid).sum(1) / valid.sum(1).clamp(min=1.0)
        mx = u.masked_fill(valid == 0, -1e4).max(1).values
        mx = torch.where(valid.sum(1) > 0, mx, torch.zeros_like(mx))
        return torch.cat([x[:, 0], mean, mx], -1)

    def encode_pair(self, a, b):
        xa, pa = self.tokens(a)
        xb, pb = self.tokens(b)
        for blk in self.cross_blocks:
            xa, xb = blk(xa, xb, pb), blk(xb, xa, pa)
        return self._pool(xa, pa), self._pool(xb, pb)

    # ------------------------------------------------------------------ têtes
    def forward(self, a, b):
        ha, hb = self.encode_pair(a, b)
        logit = (self.g(torch.cat([ha, hb], -1)) - self.g(torch.cat([hb, ha], -1))).squeeze(-1)
        aux_a = torch.sigmoid(self.aux(torch.cat([ha, hb], -1)))
        aux_b = torch.sigmoid(self.aux(torch.cat([hb, ha], -1)))
        return logit, aux_a, aux_b

    def logit(self, a, b) -> torch.Tensor:
        return self.forward(a, b)[0]

    def win_prob(self, a, b) -> torch.Tensor:
        return torch.sigmoid(self.logit(a, b))


class _FlatArgs(nn.Module):
    """Adaptateur dict -> arguments positionnels (requis par torch.jit.trace)."""

    def __init__(self, net: CombatNetV2, keys: list[str]):
        super().__init__()
        self.net = net
        self.keys = keys

    def forward(self, *xs):
        n = len(self.keys)
        return self.net(dict(zip(self.keys, xs[:n])), dict(zip(self.keys, xs[n:])))


def trace_for_inference(net: CombatNetV2, a: dict, b: dict):
    """TorchScript figé de `net` (≈1.8x plus rapide en appel unitaire, sorties identiques).

    Retourne une fonction (a, b) -> (logit, aux_a, aux_b). Les formes sont fixes (MAX_UNITS),
    seule la taille de batch varie.
    """
    import warnings

    keys = list(a.keys())
    flat = _FlatArgs(net.eval(), keys).eval()
    with warnings.catch_warnings(), torch.inference_mode():
        warnings.simplefilter("ignore")
        mod = torch.jit.freeze(torch.jit.trace(flat, tuple(a[k] for k in keys) + tuple(b[k] for k in keys)))

    def run(x: dict, y: dict):
        return mod(*[x[k] for k in keys], *[y[k] for k in keys])

    return run

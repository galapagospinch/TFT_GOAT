"""XAI (explicabilité) d'une politique acteur-critique, pour les replays du dashboard.

Pour une observation donnée, `explain_step` renvoie en UNE passe avant :
  - la distribution de la politique sur les actions légales (top-k + action choisie, son rang),
  - l'estimation de valeur du critique V(s) et l'entropie de la politique,
  - pour l'encodeur attention (`AttentionActorCritic`) : les poids d'attention du token [CLS]
    vers chaque token d'entité (board/banc/shop/traits/adversaires/global), dernière couche,
    moyenne des têtes. Le MLP n'a pas d'attention : le champ est simplement absent.

Les poids sont capturés par un forward-pre-hook sur la dernière couche du Transformer (entrée
de la couche + masque de padding), puis recalculés via `self_attn(..., need_weights=True)` sur
la même entrée normalisée (pre-LN) : aucune modification du réseau, aucun effet sur les logits.
Limite assumée : « attention de [CLS] en dernière couche » est un indicateur de saillance, pas
une attribution causale (les têtes de slot lisent aussi directement leurs propres tokens).

Branchement replay (`dashboard/replay_logger.py`) : la politique `XaiPolicySeat` dépose son
explication dans `env.xai_buffer[agent]` ; `ReplayRecorder.before_step` la récupère, ajoute
les libellés d'actions (dépendants de l'état) et l'écrit dans le round courant.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

XAI_VERSION = 1
TOP_K = 5
N_ATTN_TOKENS = 8

TOKEN_GROUPS = ("cls", "global", "board", "bench", "shop", "trait", "opp")


def _token_layout(enc) -> list[tuple[str, int]]:
    """(groupe, index dans le groupe) pour chaque position de la séquence de l'encodeur."""
    out: list[tuple[str, int]] = [("cls", 0), ("global", 0)]
    out += [("board", i) for i in range(enc.off_bench - enc.off_board)]
    out += [("bench", i) for i in range(enc.off_shop - enc.off_bench)]
    out += [("shop", i) for i in range(enc.off_trait - enc.off_shop)]
    out += [("trait", i) for i in range(enc.off_opp - enc.off_trait)]
    out += [("opp", i) for i in range(enc.n_tokens - enc.off_opp)]
    return out


class _LastLayerCapture:
    """Capture l'entrée (et le masque de padding) de la dernière couche du Transformer."""

    def __init__(self, layer):
        self.layer = layer
        self.x = None
        self.pad = None
        self.handle = layer.register_forward_pre_hook(self._hook, with_kwargs=True)

    def _hook(self, module, args, kwargs):
        self.x = args[0] if args else kwargs.get("src")
        self.pad = kwargs.get("src_key_padding_mask")

    def weights(self) -> torch.Tensor | None:
        """(B, T, T) moyenne des têtes, ou None si rien n'a été capturé."""
        if self.x is None:
            return None
        layer = self.layer
        x = layer.norm1(self.x) if getattr(layer, "norm_first", False) else self.x
        pad = self.pad
        if pad is not None and pad.dtype != torch.bool:
            pad = torch.isinf(pad) & (pad < 0)  # masque « float -inf » canonique -> bool
        _, w = layer.self_attn(x, x, x, key_padding_mask=pad, need_weights=True,
                               average_attn_weights=True)
        return w

    def close(self) -> None:
        self.handle.remove()


def _token_labels(encoder, set_content) -> dict[str, Any]:
    """Tables inverses index -> nom (champions, traits), mises en cache sur l'encodeur."""
    cache = getattr(encoder, "_xai_labels", None)
    if cache is not None:
        return cache
    champs = {i: set_content.champions[api].name if api in set_content.champions else api
              for api, i in encoder.champ_index.items()}
    traits = {i: name for name, i in encoder.trait_index.items()}
    cache = {"champ": champs, "trait": traits}
    try:
        encoder._xai_labels = cache
    except AttributeError:  # pragma: no cover - encodeur à slots
        pass
    return cache


def _describe_token(group: str, k: int, obs: dict[str, np.ndarray], labels: dict | None) -> str:
    champ = (labels or {}).get("champ", {})
    if group == "cls":
        return "[CLS]"
    if group == "global":
        return "전역 상태 (골드·레벨·체력·신)"
    if group in ("board", "bench"):
        row = obs[group][k]
        name = champ.get(int(row[0]), f"#{int(row[0])}")
        star = int(row[1])
        return f"{name} {'★' * max(star, 1)}" + (f" +{int(row[2])}아이템" if row[2] > 0 else "")
    if group == "shop":
        return f"{champ.get(int(obs['shop'][k]), '#' + str(int(obs['shop'][k])))}"
    if group == "trait":
        return f"{(labels or {}).get('trait', {}).get(k, f'trait {k}')} ({int(obs['traits'][k])})"
    if group == "opp":
        return f"상대 {k + 1}"
    return f"{group}[{k}]"


@torch.no_grad()
def explain_batch(net, obs_t: dict[str, torch.Tensor], mask_t: torch.Tensor,
                  attention: bool = True) -> dict[str, torch.Tensor | None]:
    """Une passe avant : probs (B, A), logits masqués, value (B,), poids [CLS] (B, T) ou None."""
    enc = getattr(net, "encoder", None)
    cap = None
    if attention and enc is not None and hasattr(enc, "transformer"):
        cap = _LastLayerCapture(enc.transformer.layers[-1])
    try:
        logits, value = net(obs_t, mask_t)
        attn = None
        if cap is not None:
            w = cap.weights()
            attn = None if w is None else w[:, 0, :]  # ligne du token [CLS]
    finally:
        if cap is not None:
            cap.close()
    probs = torch.softmax(logits, dim=-1) * mask_t.float()
    probs = probs / probs.sum(-1, keepdim=True).clamp(min=1e-12)
    return {"probs": probs, "logits": logits, "value": value, "attn": attn}


def build_xai(probs: np.ndarray, value: float, action: int, mask: np.ndarray,
              attn: np.ndarray | None = None, obs: dict[str, np.ndarray] | None = None,
              enc=None, labels: dict | None = None, top_k: int = TOP_K,
              n_attn: int = N_ATTN_TOKENS) -> dict:
    """Dict JSON-sérialisable d'une décision (une ligne de la batch déjà en numpy)."""
    legal = np.flatnonzero(mask)
    order = legal[np.argsort(-probs[legal], kind="stable")]
    p_legal = probs[legal]
    ent = float(-(p_legal * np.log(np.clip(p_legal, 1e-12, None))).sum())
    rank = int(np.flatnonzero(order == action)[0]) + 1 if action in set(order.tolist()) else None
    out: dict[str, Any] = {
        "action": int(action),
        "prob": round(float(probs[action]), 4),
        "rank": rank,
        "value": round(float(value), 4),
        "entropy": round(ent, 4),
        "n_legal": int(len(legal)),
        "top": [{"action": int(a), "prob": round(float(probs[a]), 4)} for a in order[:top_k]],
    }
    if attn is not None and enc is not None and obs is not None:
        layout = _token_layout(enc)
        w = np.asarray(attn, dtype=np.float64)[: len(layout)]
        groups = {g: 0.0 for g in TOKEN_GROUPS}
        for (g, _), v in zip(layout, w):
            groups[g] += float(v)
        idx = [i for i in np.argsort(-w, kind="stable") if layout[i][0] != "cls" and w[i] > 0][:n_attn]
        out["attention"] = {
            "query": "CLS",
            "layer": "last",
            "groups": {g: round(v, 4) for g, v in groups.items()},
            "top": [{"group": layout[i][0], "slot": layout[i][1],
                     "label": _describe_token(layout[i][0], layout[i][1], obs, labels),
                     "w": round(float(w[i]), 4)} for i in idx],
        }
    return out


def explain_step(net, obs: dict[str, np.ndarray], mask: np.ndarray, *, greedy: bool = False,
                 env=None, attention: bool = True, top_k: int = TOP_K) -> tuple[int, dict]:
    """Choisit l'action (échantillonnée ou greedy, comme `act`/`act_greedy`) et l'explique."""
    from .obs import batch_masks, batch_obs

    o, m = batch_obs([obs]), batch_masks([mask])
    res = explain_batch(net, o, m, attention=attention)
    probs = res["probs"][0]
    if greedy:
        action = int(res["logits"][0].argmax().item())
    else:
        action = int(torch.distributions.Categorical(probs=probs).sample().item())
    attn = None if res["attn"] is None else res["attn"][0].numpy()
    enc = getattr(net, "encoder", None)
    labels = None
    if attn is not None and env is not None:
        labels = _token_labels(env.encoder, env.set_content)
    x = build_xai(probs.numpy(), float(res["value"][0]), action, np.asarray(mask, bool),
                  attn=attn, obs=obs, enc=enc, labels=labels, top_k=top_k)
    return action, x


class XaiPolicySeat:
    """Politique picklable (siège de `SeatPolicies`) qui joue un checkpoint ET dépose son
    explication dans `env.xai_buffer[agent]` (lue par `ReplayRecorder`).

    Décision identique à `CheckpointSeat` (même distribution) ; `record=False` -> aucun XAI.
    """

    def __init__(self, path: str, greedy: bool = False, seed: int = 0, record: bool = True,
                 attention: bool = True, label: str | None = None):
        self.path, self.greedy, self.seed = str(path), greedy, seed
        self.record, self.attention, self.label = record, attention, label
        self._net = None
        self._ck_meta: dict = {}

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_net"] = None
        return d

    def _load(self, env) -> None:
        from .checkpoint import load_policy

        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        self._net, ck = load_policy(self.path, "cpu", env=env)
        self._ck_meta = {
            "checkpoint": self.path,
            "label": self.label,
            "encoder_type": ck.get("encoder_type", "mlp"),
            "mode": "greedy" if self.greedy else "sample",
        }

    def __call__(self, env, agent, obs, info, rng):
        if self._net is None:
            self._load(env)
        mask = info["action_mask"]
        if not self.record:
            from .obs import batch_masks, batch_obs

            o, m = batch_obs([obs]), batch_masks([mask])
            with torch.no_grad():
                if self.greedy:
                    return int(self._net.act_greedy(o, m).item())
                return int(self._net.act(o, m)[0].item())
        action, x = explain_step(self._net, obs, mask, greedy=self.greedy, env=env,
                                 attention=self.attention)
        if getattr(env, "xai_buffer", None) is None:
            env.xai_buffer = {}
        if getattr(env, "xai_meta", None) is None:
            env.xai_meta = {}
        env.xai_buffer[agent] = x
        env.xai_meta[agent] = self._ck_meta
        return action

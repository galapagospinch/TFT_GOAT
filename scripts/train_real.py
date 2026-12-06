"""Entraînement « réel » sur le contenu CDragon Set 17 complet + évaluation vs bots + rapport.

Pipeline (tout sur fast_env, bit-exact avec TftEnv) :
  1. Dimensions : l'Encoder dérive n_champ / n_trait du contenu chargé ; le réseau est construit
     dessus (aucune constante 8 champions du contenu synthétique).
  2. BC (behaviour cloning) : démonstrations du bot scripté au siège 0 (obs encodées), le réseau
     imite ses actions (cross-entropy masquée) + la tête valeur apprend le retour Monte-Carlo.
     Raison : PPO depuis zéro contre 7 bots scriptés reçoit une récompense quasi constante
     (~8e) et ne décolle pas (constaté sur ce repo).
  3. PPO : siège 0 = agent, 7 sièges = bots scriptés (BotSeatsEnv), N envs en sous-processus.
     Récompense = placement terminal (1er +1 … 8e −1), inchangée.
  4. Éval : parties tenues à l'écart (seeds ≥ 1e6), agent greedy au siège 0 contre 7 bots ;
     baselines (aléatoire, non entraîné, BC seul, bot scripté au siège 0) sur les MÊMES seeds.
  5. Rapport markdown + JSON.

Usage :
  .venv/bin/python -m scripts.train_real --episodes 2000 --eval-games 1000
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch

from fast_env import make_vec_env
from fast_env.rollout_vec import collect_games_vec
from fast_env.vector_env import _EnvSpec
from tft_goat.agent.config import PPOConfig
from tft_goat.agent.network import ActorCritic
from tft_goat.agent.obs import OBS_KEYS, batch_masks, batch_obs
from tft_goat.agent.ppo import ppo_update
from tft_goat.agent.rollout import Batch

SEAT = "player_0"


# ============================================================== démonstrations (BC)
def _demo_worker(args):
    seeds, gamma = args
    torch.set_num_threads(1)
    from tft_goat.agent.scripted import scripted_action

    env = _EnvSpec(compute_obs_for=frozenset({SEAT}))()
    out = {k: [] for k in OBS_KEYS}
    masks, acts, rets = [], [], []
    for seed in seeds:
        obs, infos = env.reset(seed=seed)
        traj = []
        while env.agents and SEAT in env.agents:
            acts_d = {a: scripted_action(env._state, env._state.players[a]) for a in env.agents}
            traj.append((obs[SEAT], infos[SEAT]["action_mask"], acts_d[SEAT]))
            obs, rew, term, trunc, infos = env.step(acts_d)
            if term.get(SEAT) or trunc.get(SEAT):
                break
        final = (4.5 - env._state.players[SEAT].placement) / 3.5
        T = len(traj)
        for t, (o, m, a) in enumerate(traj):
            for k in OBS_KEYS:
                out[k].append(o[k])
            masks.append(m)
            acts.append(a)
            rets.append(final * gamma ** (T - 1 - t))
    return ({k: np.stack(v) for k, v in out.items()}, np.stack(masks), np.array(acts), np.array(rets, np.float32))


def collect_demos(n_games: int, workers: int, gamma: float, seed0: int = 500_000):
    seeds = list(range(seed0, seed0 + n_games))
    chunks = [(seeds[i::workers], gamma) for i in range(workers)]
    with mp.get_context("fork").Pool(workers) as pool:
        parts = pool.map(_demo_worker, chunks)
    obs = {k: np.concatenate([p[0][k] for p in parts]) for k in OBS_KEYS}
    return obs, np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts]), np.concatenate([p[3] for p in parts])


def train_bc(policy, demos, epochs: int, lr: float, batch: int = 1024) -> list[dict]:
    obs, masks, acts, rets = demos
    n = len(acts)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    hist = []
    idx = np.arange(n)
    for ep in range(epochs):
        np.random.shuffle(idx)
        tot_ce = tot_v = tot_acc = 0.0
        for s in range(0, n, batch):
            mb = idx[s:s + batch]
            o = {k: torch.from_numpy(obs[k][mb]).float() for k in OBS_KEYS}
            m = torch.from_numpy(masks[mb]).bool()
            a = torch.from_numpy(acts[mb]).long()
            r = torch.from_numpy(rets[mb])
            logits, value = policy(o, m)
            ce = torch.nn.functional.cross_entropy(logits, a)
            vl = ((value - r) ** 2).mean()
            loss = ce + 0.5 * vl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            opt.step()
            tot_ce += ce.item() * len(mb)
            tot_v += vl.item() * len(mb)
            tot_acc += float((logits.argmax(-1) == a).float().sum())
        row = {"epoch": ep + 1, "ce": round(tot_ce / n, 4), "value_mse": round(tot_v / n, 4), "acc": round(tot_acc / n, 4)}
        hist.append(row)
        print("BC", json.dumps(row), flush=True)
    return hist


# ============================================================== évaluation
class _Eval:
    """Une politique au siège 0 (greedy / sample / random / scripted) ; 7 bots `opp`."""

    def __init__(self, kind: str, state_dict=None, dims=None, opp: str = "scripted"):
        self.kind, self.state_dict, self.dims, self.opp = kind, state_dict, dims, opp

    def __call__(self, seeds):
        torch.set_num_threads(1)
        from tft_goat.agent.scripted import scripted_action

        spec = _EnvSpec(learners=(SEAT,), bot=self.opp)
        env = spec()
        net = None
        if self.state_dict is not None:
            n_champ, n_trait, hidden = self.dims
            net = ActorCritic(n_champ, n_trait, hidden_dim=hidden)
            net.load_state_dict(self.state_dict)
            net.eval()
        res = []
        for seed in seeds:
            rng = np.random.default_rng(seed + 77)
            torch.manual_seed(seed)
            obs, infos = env.reset(seed=seed)
            steps = 0
            while env.agents:
                if self.kind == "scripted":
                    a = scripted_action(env._state, env._state.players[SEAT])
                elif self.kind == "random":
                    a = int(rng.choice(np.flatnonzero(infos[SEAT]["action_mask"])))
                else:
                    with torch.no_grad():
                        o, m = batch_obs([obs[SEAT]]), batch_masks([infos[SEAT]["action_mask"]])
                        a = int(net.act_greedy(o, m).item()) if self.kind == "greedy" else int(net.act(o, m)[0].item())
                obs, _, _, _, infos = env.step({SEAT: a})
                steps += 1
            p = env._state.players[SEAT]
            res.append({"seed": seed, "placement": p.placement, "steps": steps,
                        "last_round": env._state.round_index, "final_level": p.level, "final_gold": p.gold})
        return res


def evaluate(evaluator: _Eval, seeds: list[int], workers: int) -> dict:
    chunks = [seeds[i::workers] for i in range(workers)]
    t0 = time.perf_counter()
    with mp.get_context("fork").Pool(workers) as pool:
        rows = [r for part in pool.map(evaluator, chunks) for r in part]
    dt = time.perf_counter() - t0
    pl = np.array([r["placement"] for r in rows], float)
    se = pl.std(ddof=1) / np.sqrt(len(pl))
    return {
        "n": len(pl), "mean_placement": round(float(pl.mean()), 3), "ci95": round(1.96 * float(se), 3),
        "win_rate": round(float((pl == 1).mean()), 4), "top4_rate": round(float((pl <= 4).mean()), 4),
        "hist": [int((pl == k).sum()) for k in range(1, 9)],
        "mean_final_level": round(float(np.mean([r["final_level"] for r in rows])), 2),
        "seconds": round(dt, 2), "games_per_s": round(len(pl) / dt, 2),
        "_placements": [int(x) for x in pl],
    }


# ============================================================== main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=2000, help="parties PPO minimum")
    ap.add_argument("--n-envs", type=int, default=16)
    ap.add_argument("--games-per-iter", type=int, default=32)
    ap.add_argument("--demo-games", type=int, default=400)
    ap.add_argument("--bc-epochs", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--entropy", type=float, default=0.01)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval-games", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--out", default="runs/real_ppo")
    ap.add_argument("--report", default="reports/real_data_training_report")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rep: dict = {"args": vars(args), "machine": {"cpus": os.cpu_count(), "python": platform.python_version(),
                                                 "torch": torch.__version__}}
    t_all = time.perf_counter()

    # ---- 1. contenu + dimensions
    from tft_goat.config import cdragon_snapshot_path
    from tft_goat.data.content import load_set
    from tft_goat.env.actions import NUM_ACTIONS
    from tft_goat.env.encoding import Encoder
    from tft_goat.env.shop import Pool

    content = load_set()
    enc = Encoder(content)
    pool = Pool(content)
    snap = cdragon_snapshot_path()
    rep["content"] = {
        "snapshot": str(snap.relative_to(Path.cwd())) if snap.is_relative_to(Path.cwd()) else str(snap),
        "snapshot_bytes": snap.stat().st_size, "patch": content.patch,
        "champions": len(content.champions), "traits": len(content.traits), "items": len(content.items),
        "augments": len(content.augments),
        "shop_pool_by_cost": {c: len(pool.champions_of_cost(c)) for c in range(1, 6)},
    }
    rep["spaces"] = {"n_champ": enc.n_champ, "n_trait": enc.n_trait, "embedding_rows": enc.n_champ + 1,
                     "obs": {k: list(v.shape) for k, v in enc.observation_space().spaces.items()},
                     "actions": NUM_ACTIONS}
    print(json.dumps(rep["content"]), json.dumps(rep["spaces"]), flush=True)
    dims = (enc.n_champ, enc.n_trait, args.hidden)
    cfg = PPOConfig(hidden_dim=args.hidden, entropy_coef=args.entropy, lr=args.lr, update_epochs=4,
                    minibatch_size=512)
    policy = ActorCritic(enc.n_champ, enc.n_trait, hidden_dim=args.hidden)
    rep["n_params"] = sum(p.numel() for p in policy.parameters())
    untrained_sd = {k: v.clone() for k, v in policy.state_dict().items()}

    # ---- 2. BC
    t0 = time.perf_counter()
    demos = collect_demos(args.demo_games, args.workers, cfg.gamma)
    t1 = time.perf_counter()
    torch.set_num_threads(args.workers)
    rep["bc"] = {"demo_games": args.demo_games, "transitions": int(len(demos[2])),
                 "collect_s": round(t1 - t0, 1)}
    rep["bc"]["history"] = train_bc(policy, demos, args.bc_epochs, lr=3e-4)
    rep["bc"]["train_s"] = round(time.perf_counter() - t1, 1)
    bc_sd = {k: v.clone() for k, v in policy.state_dict().items()}
    del demos

    # ---- 3. PPO vs 7 bots scriptés
    venv = make_vec_env(args.n_envs, learners=(SEAT,), bot="scripted")
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    episodes, it, seed = 0, 0, 0
    rep["ppo"] = []
    t_ppo = time.perf_counter()
    while episodes < args.episodes:
        it += 1
        torch.set_num_threads(1)
        ta = time.perf_counter()
        # min_steps petit : chaque slot joue au moins 1 partie ; on boucle jusqu'à games_per_iter
        batches = []
        while sum(b.n_games for b in batches) < args.games_per_iter:
            batches.append(collect_games_vec(venv, policy, 1, cfg.gamma, cfg.gae_lambda, seed0=seed))
            seed += args.n_envs
        batch = _merge(batches)
        tb = time.perf_counter()
        torch.set_num_threads(args.workers)
        m = ppo_update(policy, opt, batch, cfg)
        tc = time.perf_counter()
        episodes += batch.n_games
        place = 4.5 - 3.5 * batch.mean_game_reward
        row = {"it": it, "episodes": episodes, "games": batch.n_games, "transitions": len(batch),
               "mean_placement_train": round(place, 3), "collect_s": round(tb - ta, 2), "update_s": round(tc - tb, 2),
               **{k: round(v, 4) for k, v in m.items()}}
        rep["ppo"].append(row)
        print("PPO", json.dumps(row), flush=True)
    venv.close()
    rep["ppo_seconds"] = round(time.perf_counter() - t_ppo, 1)
    rep["ppo_episodes"] = episodes
    torch.save({"state_dict": policy.state_dict(), "n_champ": enc.n_champ, "n_trait": enc.n_trait,
                "hidden": args.hidden}, out / "policy.pt")
    final_sd = {k: v.clone() for k, v in policy.state_dict().items()}

    # ---- 4. évaluation sur seeds tenues à l'écart
    seeds = list(range(1_000_000, 1_000_000 + args.eval_games))
    ev = {}
    plan = [
        ("ppo_final_greedy", _Eval("greedy", final_sd, dims)),
        ("ppo_final_sample", _Eval("sample", final_sd, dims)),
        ("bc_only_greedy", _Eval("greedy", bc_sd, dims)),
        ("untrained_greedy", _Eval("greedy", untrained_sd, dims)),
        ("random_policy", _Eval("random")),
        ("scripted_bot", _Eval("scripted")),
        ("ppo_final_greedy_vs_random", _Eval("greedy", final_sd, dims, opp="random")),
        ("scripted_bot_vs_random", _Eval("scripted", opp="random")),
    ]
    for name, e in plan:
        ev[name] = evaluate(e, seeds, args.workers)
        print("EVAL", name, json.dumps({k: v for k, v in ev[name].items() if k != "_placements"}), flush=True)
    rep["eval"] = ev
    a, b = np.array(ev["ppo_final_greedy"]["_placements"]), np.array(ev["scripted_bot"]["_placements"])
    d = a - b  # appariement par seed : même lobby, même RNG initial
    rep["paired_vs_scripted"] = {"mean_diff": round(float(d.mean()), 3),
                                 "ci95": round(1.96 * float(d.std(ddof=1) / np.sqrt(len(d))), 3)}
    rep["total_seconds"] = round(time.perf_counter() - t_all, 1)
    for v in ev.values():
        v.pop("_placements", None)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report + ".json").write_text(json.dumps(rep, indent=2))
    Path(args.report + ".md").write_text(render_report(rep))
    print("rapport :", args.report + ".md")


def _merge(batches: list[Batch]) -> Batch:
    n = sum(b.n_games for b in batches)
    return Batch(
        obs=[o for b in batches for o in b.obs], masks=[m for b in batches for m in b.masks],
        actions=np.concatenate([b.actions for b in batches]), logprobs=np.concatenate([b.logprobs for b in batches]),
        advantages=np.concatenate([b.advantages for b in batches]), returns=np.concatenate([b.returns for b in batches]),
        values=np.concatenate([b.values for b in batches]),
        mean_game_reward=float(sum(b.mean_game_reward * b.n_games for b in batches) / max(n, 1)),
        mean_game_len=float(sum(b.mean_game_len * b.n_games for b in batches) / max(n, 1)), n_games=n,
    )


def render_report(rep: dict) -> str:
    c, s, ev = rep["content"], rep["spaces"], rep["eval"]
    L = ["# Entraînement sur données réelles Set 17 — rapport", "",
         f"Généré par `scripts/train_real.py` — durée totale {rep['total_seconds'] / 60:.1f} min "
         f"({rep['machine']['cpus']} vCPU, torch {rep['machine']['torch']}).", "",
         "## 1. Données et dimensions", "",
         f"- Snapshot : `{c['snapshot']}` ({c['snapshot_bytes'] / 1e6:.1f} MB), patch {c['patch']}",
         f"- Contenu : **{c['champions']} champions**, {c['traits']} traits, {c['items']} items, {c['augments']} augments",
         f"- Pool de boutique par coût : {c['shop_pool_by_cost']}",
         f"- Observation : " + ", ".join(f"`{k}` {tuple(v)}" for k, v in s["obs"].items()),
         f"- Embedding champions : {s['embedding_rows']} lignes (0 = vide) · actions : Discrete({s['actions']})",
         f"- Réseau ActorCritic : {rep['n_params']:,} paramètres (hidden {rep['args']['hidden']})", "",
         "## 2. Entraînement", "",
         f"**BC** : {rep['bc']['demo_games']} parties de démonstration du bot scripté (siège 0), "
         f"{rep['bc']['transitions']:,} transitions, {rep['bc']['collect_s']} s de collecte + {rep['bc']['train_s']} s d'entraînement.", "",
         "| époque | cross-entropy | précision imitation | MSE valeur |", "|---:|---:|---:|---:|"]
    L += [f"| {h['epoch']} | {h['ce']} | {h['acc']:.1%} | {h['value_mse']} |" for h in rep["bc"]["history"]]
    L += ["", f"**PPO** vs 7 bots scriptés : **{rep['ppo_episodes']} parties** en {rep['ppo_seconds'] / 60:.1f} min "
          f"(lr {rep['args']['lr']}, entropie {rep['args']['entropy']}, {rep['args']['n_envs']} envs en sous-processus).", "",
          "| itér. | parties cumulées | placement moyen (entraînement, échantillonné) | entropie | perte valeur |", "|---:|---:|---:|---:|---:|"]
    rows = rep["ppo"]
    step = max(1, len(rows) // 15)
    for r in rows[::step] + ([rows[-1]] if (len(rows) - 1) % step else []):
        L.append(f"| {r['it']} | {r['episodes']} | {r['mean_placement_train']:.2f} | {r['entropy']:.3f} | {r['value_loss']:.4f} |")
    L += ["", "## 3. Évaluation (seeds tenues à l'écart, mêmes seeds pour chaque ligne)", "",
          "Siège 0 = politique évaluée ; 7 autres sièges = bots. Placement : 1 = meilleur, hasard = 4,5.", "",
          "| Politique au siège 0 | Adversaires | Parties | Placement moyen ± IC95 | 1er | Top-4 | Niveau final moyen |",
          "|---|---|---:|---:|---:|---:|---:|"]
    labels = {
        "ppo_final_greedy": ("**PPO final (greedy)**", "7 scriptés"), "ppo_final_sample": ("PPO final (échantillonné)", "7 scriptés"),
        "bc_only_greedy": ("BC seul (avant PPO)", "7 scriptés"), "untrained_greedy": ("Réseau non entraîné", "7 scriptés"),
        "random_policy": ("Aléatoire légal", "7 scriptés"), "scripted_bot": ("Bot scripté (référence)", "7 scriptés"),
        "ppo_final_greedy_vs_random": ("**PPO final (greedy)**", "7 aléatoires"), "scripted_bot_vs_random": ("Bot scripté", "7 aléatoires"),
    }
    for k, (lab, opp) in labels.items():
        e = ev[k]
        L.append(f"| {lab} | {opp} | {e['n']} | {e['mean_placement']:.2f} ± {e['ci95']:.2f} | {e['win_rate']:.1%} | {e['top4_rate']:.1%} | {e['mean_final_level']} |")
    p = rep["paired_vs_scripted"]
    L += ["", f"Comparaison appariée (même seed) PPO − bot scripté : **{p['mean_diff']:+.2f} ± {p['ci95']:.2f}** places "
          "(négatif = PPO meilleur).", "",
          "Histogramme des placements (1er → 8e) :", ""]
    for k in ("ppo_final_greedy", "bc_only_greedy", "scripted_bot", "random_policy"):
        L.append(f"- {labels[k][0]} : {ev[k]['hist']}")
    L += ["", "## 4. Débit", "",
          f"- Éval PPO vs scriptés : {ev['ppo_final_greedy']['games_per_s']} parties/s ({rep['machine']['cpus']} workers)",
          f"- Collecte PPO : voir `collect_s` par itération dans le JSON.", ""]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()

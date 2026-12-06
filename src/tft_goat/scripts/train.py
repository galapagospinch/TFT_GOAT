"""Entraînement PPO : lobbies mixtes (learner + scripted/random + self-play figé), curriculum,
reward shaping configurable, collecte multi-workers, checkpoints réguliers.

Usage :
  # config YAML (recommandé)
  .venv/bin/python -m tft_goat.scripts.train --config configs/ppo_train.yaml
  # Colab T4
  .venv/bin/python -m tft_goat.scripts.train --config configs/ppo_train.yaml --device cuda \
      --num-workers 2 --batch-size 2048
  # surcharge fine
  .venv/bin/python -m tft_goat.scripts.train --config configs/ppo_train.yaml \
      --set reward.hp_loss=0.5 --set run.total_games=1000
  # ancien usage (toujours accepté)
  .venv/bin/python -m tft_goat.scripts.train --content synthetic --iterations 30
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..agent.benchmark import run_benchmark
from ..agent.checkpoint import load_checkpoint, save_checkpoint
from ..agent.collect import FrozenPool, play_games
from ..agent.league import LeaguePool
from ..agent.factory import ENCODER_TYPES, build_policy
from ..agent.kl_ppo import KLSchedule, PolicyFreeze, critic_parameters, frozen_reference, reference_logprobs
from ..agent.ppo import ppo_update
from ..agent.reward import RewardConfig
from ..agent.runner import EnvSpec
from ..agent.train_config import (
    dump_config,
    load_config,
    lobby_at,
    model_cfg,
    ppo_config,
    resolve_device,
)
from ..agent.vec import make_vec_runner


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PPO self-play / mixed-lobby trainer")
    p.add_argument("--config", default=None, help="YAML (ex. configs/ppo_train.yaml)")
    p.add_argument("--set", action="append", default=[], metavar="a.b=v",
                   help="surcharge de config (répétable)")
    p.add_argument("--device", default=None, help="auto | cpu | cuda")
    p.add_argument("--batch-size", type=int, default=None, help="taille de minibatch PPO")
    p.add_argument("--num-workers", type=int, default=None, help="processus de simulation (0 = in-process)")
    p.add_argument("--num-envs", type=int, default=None, help="parties simulées en parallèle")
    p.add_argument("--checkpoint-every", type=int, default=None, help="itérations entre checkpoints")
    p.add_argument("--total-games", type=int, default=None, help="budget d'épisodes (parties)")
    p.add_argument("--games-per-iter", type=int, default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resume", default=None, help="checkpoint à reprendre")
    p.add_argument("--init-from", default=None,
                   help="poids de départ sans reprendre les compteurs (= run.init_from)")
    p.add_argument("--torch-threads", type=int, default=None)
    p.add_argument("--encoder-type", choices=ENCODER_TYPES, default=None,
                   help="encodeur de la policy : mlp (défaut) | attention (= model.encoder_type)")
    p.add_argument("--fast-env", action=argparse.BooleanOptionalAction, default=None,
                   help="simule avec FastTftEnv (fast_env/, bit-exact) (= env.fast)")
    # compat avec l'ancien CLI
    p.add_argument("--content", choices=["synthetic", "real"], default=None)
    p.add_argument("--resolver", choices=["default", "heuristic", "neural", "combatnet", "engine", "tick"], default=None)
    p.add_argument("--surrogate", default=None)
    p.add_argument("--iterations", type=int, default=None, help="(compat) = total_games / games_per_iter")
    p.add_argument("--rollout-steps", type=int, default=None, help="(compat, ignoré)")
    p.add_argument("--eval-games", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=None)
    return p


def resolve_args(args) -> dict:
    sets = list(args.set)
    direct = {
        "run.device": args.device, "ppo.minibatch_size": args.batch_size,
        "collect.num_workers": args.num_workers, "collect.num_envs": args.num_envs,
        "run.checkpoint_every": args.checkpoint_every, "run.total_games": args.total_games,
        "run.games_per_iter": args.games_per_iter, "run.out": args.out, "run.seed": args.seed,
        "run.resume": args.resume, "run.init_from": args.init_from, "run.torch_threads": args.torch_threads,
        "env.content": args.content, "env.resolver": args.resolver, "env.surrogate": args.surrogate,
        "run.eval_games": args.eval_games, "run.eval_every": args.eval_every,
        "model.encoder_type": args.encoder_type, "env.fast": args.fast_env,
    }
    pre = [f"{k}={json.dumps(v)}" for k, v in direct.items() if v is not None]
    cfg = load_config(args.config, pre + sets)
    if args.iterations is not None:
        cfg["run"]["total_games"] = args.iterations * cfg["run"]["games_per_iter"]
    return cfg


def _fmt_terms(terms: dict[str, float]) -> str:
    return " ".join(f"{k}={v:+.2f}" for k, v in sorted(terms.items()))


def _evaluate(policy, env_spec, run, coll, device, seed: int) -> dict:
    policy.eval()
    ev = run_benchmark(policy, env_spec, int(run["eval_games"]), hero="policy",
                       opponents="scripted", num_workers=int(coll["num_workers"]),
                       num_envs=int(coll["num_envs"]), seed=seed, device=device)
    h = ev["hero_stats"]
    print(f"     EVAL vs 7 scripted ({ev['n_games']} parties) : place {h['mean_placement']:.2f} "
          f"top4 {h['top4_rate']:.2f} win {h['win_rate']:.2f}", flush=True)
    return {k2: h[k2] for k2 in ("mean_placement", "top4_rate", "win_rate")}


def train(cfg: dict) -> dict:
    run = cfg["run"]
    device = resolve_device(run["device"])
    if run.get("torch_threads"):
        torch.set_num_threads(int(run["torch_threads"]))
    pcfg = ppo_config(cfg, device)
    torch.manual_seed(pcfg.seed)
    np.random.seed(pcfg.seed)
    rng = np.random.default_rng(pcfg.seed)

    env_spec = EnvSpec(**cfg["env"])
    reward_cfg = RewardConfig.from_dict(cfg["reward"])
    probe = env_spec.make()
    enc_type, mcfg = cfg["model"]["encoder_type"], model_cfg(cfg)
    policy = build_policy(enc_type, probe, mcfg).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=pcfg.lr, eps=1e-5)

    out = Path(run["out"])
    out.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, out / "config.yaml")

    games_seen, it0 = 0, 0
    if run.get("resume"):
        ck = load_checkpoint(run["resume"], device)
        policy.load_state_dict(ck["state_dict"])
        if "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
        games_seen, it0 = int(ck.get("games_seen", 0)), int(ck.get("iteration", 0))
        print(f"reprise depuis {run['resume']} (it {it0}, {games_seen} parties)")
    elif run.get("init_from"):
        ck = load_checkpoint(run["init_from"], device)
        if ck.get("encoder_type", "mlp") != enc_type:
            raise ValueError(f"init_from {run['init_from']} : encodeur {ck.get('encoder_type')} "
                             f"!= model.encoder_type {enc_type}")
        policy.load_state_dict(ck["state_dict"])
        print(f"poids initiaux : {run['init_from']} (compteurs remis à 0)")
    elif int((cfg.get("bc") or {}).get("games", 0)) > 0:
        # warm-start BC du bot scripté (PR attention-encoder) : stabilise le PPO depuis zéro
        from ..agent.bc import behavior_clone, collect_scripted_demos

        bc = cfg["bc"]
        t_bc = time.time()
        demos = collect_scripted_demos(probe, int(bc["games"]), pcfg.gamma)
        policy.train()
        bc_stats = behavior_clone(policy, demos, epochs=int(bc.get("epochs", 4)),
                                  lr=float(bc.get("lr", 1e-3)), device=device,
                                  log=lambda r: print(f"BC {r}", flush=True))
        with (out / "train_log.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"type": "bc", "seconds": time.time() - t_bc, **bc_stats}) + "\n")
        save_checkpoint(out / "policy_bc.pt", policy, env={"content": env_spec.content,
                        "resolver": env_spec.resolver}, iteration=0, games_seen=0, train_config=cfg,
                        metrics=bc_stats, encoder_type=enc_type, model_cfg=model_cfg(cfg))
    lg = cfg.get("league") or {}
    env_meta = {"content": env_spec.content, "resolver": env_spec.resolver}
    ck_meta = {"encoder_type": enc_type, "model_cfg": mcfg}
    if lg.get("enabled"):
        from ..agent.checkpoint import load_policy

        pool = LeaguePool(int(lg.get("max_size", 8)), lg.get("sampling", "pfsp"),
                          float(lg.get("pfsp_power", 2.0)), float(lg.get("recent_prob", 0.25)),
                          save_dir=(out / "league") if lg.get("save_snapshots", True) else None)
        for m in lg.get("init_pool") or []:
            anchor, _ = load_policy(m["path"], device, env=probe)
            pool.add(anchor, m["name"], anchor=True, copy_policy=False)
            print(f"ligue : ancre {m['name']} <- {m['path']}")
    else:
        pool = FrozenPool(int(cfg["lobby"]["frozen_pool_size"]))
    del probe
    # transition BC -> PPO (agent/kl_ppo.py) : ancre KL = policy juste après BC (ou reprise)
    kls = KLSchedule.from_dict(cfg.get("kl"))
    ref_policy = frozen_reference(policy) if kls.enabled else None
    critic_opt = (torch.optim.Adam(critic_parameters(policy), lr=kls.critic_warmup_lr, eps=1e-5)
                  if kls.critic_warmup_iters > 0 else None)

    total, gpi = int(run["total_games"]), int(run["games_per_iter"])
    n_iters = max(1, -(-(total - games_seen) // gpi))
    coll = cfg["collect"]
    vec = make_vec_runner(min(int(coll["num_envs"]), gpi), int(coll["num_workers"]), env_spec, reward_cfg)
    history: list[dict] = []
    log_path = out / "train_log.jsonl"
    print(f"encoder={enc_type} fast_env={env_spec.fast} "
          f"device={device} workers={coll['num_workers']} envs={coll['num_envs']} "
          f"budget={total} parties ({n_iters} it × {gpi}) reward={reward_cfg.to_dict()}")
    t_start = time.time()
    # éval à seed fixe (common random numbers) -> comparaisons entre itérations moins bruitées
    fixed_eval = bool(run.get("eval_fixed_seed", False))
    best = {"mean_placement": float("inf"), "iteration": None}

    def _eval_seed(it: int) -> int:
        return 900_000 if fixed_eval else 900_000 + it * 1000

    def _maybe_best(ev: dict, it: int) -> None:
        if run.get("save_best") and ev["mean_placement"] < best["mean_placement"]:
            best.update(mean_placement=ev["mean_placement"], iteration=it)
            save_checkpoint(out / "policy_best.pt", policy, optimizer=optimizer, env=env_meta,
                            iteration=it, games_seen=games_seen, train_config=cfg,
                            metrics={"eval_vs_scripted": ev}, **ck_meta)
            print(f"     BEST -> policy_best.pt (it {it}, place {ev['mean_placement']:.2f})", flush=True)

    if run.get("eval_at_start") and run["eval_every"]:
        ev0 = _evaluate(policy, env_spec, run, coll, device, _eval_seed(it0))
        rec0 = {"iteration": it0, "games_seen": games_seen, "phase": "start", "eval_vs_scripted": ev0}
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec0) + "\n")
        _maybe_best(ev0, it0)
    try:
        for k in range(1, n_iters + 1):
            it = it0 + k
            progress = games_seen / max(1, total)
            warm = k <= kls.critic_warmup_iters
            if pcfg.lr and (cfg["ppo"].get("anneal_lr", True) or kls.lr_warmup > 0):
                lr = pcfg.lr * (max(0.05, 1.0 - progress) if cfg["ppo"].get("anneal_lr", True) else 1.0)
                # (c) warm-up du LR, compté à partir de la première itération PPO (après le critique)
                ppo_p = max(0.0, (k - 1 - kls.critic_warmup_iters) * gpi / max(1, total))
                for g in optimizer.param_groups:
                    g["lr"] = lr * kls.lr_scale(ppo_p)
            beta = kls.beta(progress) if ref_policy is not None else 0.0
            lobby = lobby_at(cfg, progress)
            t0 = time.time()
            policy.eval()
            batch, st = play_games(vec, policy, gpi, lambda _i, lb=lobby: lb, device=device,
                                   seed=pcfg.seed * 1_000_003 + games_seen, frozen_pool=pool,
                                   gamma=pcfg.gamma, lam=1.0 if warm else pcfg.gae_lambda)
            t_col = time.time() - t0
            if isinstance(pool, LeaguePool):
                pool.record(st.episodes)
            policy.train()
            t1 = time.time()
            metrics: dict = {}
            if len(batch) and warm:
                # (a) warm-up du critique : retours Monte-Carlo, policy gelée
                with PolicyFreeze(policy):
                    metrics = ppo_update(policy, critic_opt, batch, pcfg, critic_only=True)
            elif len(batch):
                ref_logp = None
                if beta > 0:
                    obs_t = {kk: torch.as_tensor(v, device=device) for kk, v in batch.obs.items()}
                    ref_logp = reference_logprobs(ref_policy, obs_t,
                                                  torch.as_tensor(batch.masks, device=device))
                metrics = ppo_update(policy, optimizer, batch, pcfg, ref_logp=ref_logp, kl_coef=beta)
            metrics["phase"] = "critic_warmup" if warm else "ppo"
            metrics["kl_beta"] = beta if not warm else 0.0
            metrics["lr"] = optimizer.param_groups[0]["lr"] if not warm else 0.0
            t_upd = time.time() - t1
            games_seen += st.n_games
            rec = {
                "iteration": it, "games_seen": games_seen, "lobby": lobby.__dict__,
                "transitions": len(batch), "learner_mean_placement": st.mean_placement("learner"),
                "learner_top4": st.top4("learner"),
                "scripted_mean_placement": st.mean_placement("scripted"),
                "mean_return": st.mean_learner_return, "decisions_per_traj": st.mean_decisions,
                "reward_terms": st.reward_terms, "collect_s": t_col, "update_s": t_upd,
                "games_per_s": st.n_games / max(t_col, 1e-9), **metrics,
            }
            if isinstance(pool, LeaguePool):
                fr = st.placements.get("frozen", [])
                rec["frozen_mean_placement"] = float(np.mean(fr)) if fr else None
                rec["league"] = [{k: m[k] for k in ("name", "games", "win_rate", "sample_weight")}
                                 for m in pool.summary()]
            print(f"it {it:4d} | games {games_seen:5d} | lobby L{lobby.learner}/F{lobby.frozen}/"
                  f"S{lobby.scripted}/R{lobby.random} | learner place {rec['learner_mean_placement']:.2f} "
                  f"top4 {rec['learner_top4']:.2f} | ret {st.mean_learner_return:+.2f} "
                  f"[{_fmt_terms(st.reward_terms)}] | trans {len(batch)} | "
                  f"{rec['games_per_s']:.2f} g/s upd {t_upd:.1f}s | "
                  f"H {metrics.get('entropy', 0):.2f} kl {metrics.get('approx_kl', 0):.3f} "
                  f"klref {metrics.get('kl_ref', 0):.3f} β {metrics['kl_beta']:.3f} [{metrics['phase']}]",
                  flush=True)

            snap_every = int(cfg["lobby"]["frozen_snapshot_every"])
            if snap_every and it % snap_every == 0:
                if isinstance(pool, LeaguePool):
                    def _save(path, _it=it, _gs=games_seen):
                        return save_checkpoint(path, policy, env=env_meta, iteration=_it,
                                               games_seen=_gs, **ck_meta)
                    pool.add(policy, f"snap_it{it}", iteration=it, save_fn=_save)
                    print("     ligue : " + " ".join(
                        f"{m['name']}(p_win {m['win_rate']:.2f}, w {m['sample_weight']:.2f})"
                        for m in pool.summary()), flush=True)
                else:
                    pool.add(policy)
            if run["eval_every"] and (it % int(run["eval_every"]) == 0 or k == n_iters):
                rec["eval_vs_scripted"] = _evaluate(policy, env_spec, run, coll, device, _eval_seed(it))
                _maybe_best(rec["eval_vs_scripted"], it)
            history.append(rec)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            if it % int(run["checkpoint_every"]) == 0 or k == n_iters:
                save_checkpoint(out / f"policy_it{it}.pt", policy, optimizer=optimizer, env=env_meta,
                                iteration=it, games_seen=games_seen, train_config=cfg, metrics=rec, **ck_meta)
                save_checkpoint(out / "policy_last.pt", policy, optimizer=optimizer, env=env_meta,
                                iteration=it, games_seen=games_seen, train_config=cfg, metrics=rec, **ck_meta)
    finally:
        vec.close()
        if isinstance(pool, LeaguePool):
            pool.save_index(out / "league.json")
    final = save_checkpoint(out / "policy_final.pt", policy, optimizer=optimizer, env=env_meta,
                            iteration=it0 + n_iters, games_seen=games_seen, train_config=cfg,
                            metrics=history[-1] if history else {}, **ck_meta)
    print(f"terminé en {time.time() - t_start:.0f}s — {games_seen} parties — checkpoint {final}")
    if best["iteration"] is not None:
        print(f"meilleur checkpoint : it {best['iteration']} (place {best['mean_placement']:.2f})")
    return {"history": history, "checkpoint": str(final), "games_seen": games_seen, "best": best}


def main() -> None:
    args = build_parser().parse_args()
    train(resolve_args(args))


if __name__ == "__main__":
    main()

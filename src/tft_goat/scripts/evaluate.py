"""Benchmark automatique d'un checkpoint PPO contre les bots scriptés (et aléatoires).

Usage :
  .venv/bin/python -m tft_goat.scripts.evaluate --checkpoint runs/ppo/policy_final.pt \
      --games 300 --num-workers 3 --baselines \
      --out-md reports/benchmark_report.md --out-json reports/benchmark_report.json

Configurations jouées (héros = 1 siège tiré au hasard, 7 adversaires) :
  - policy (échantillonnage) vs 7 scripted          [toujours]
  - policy (greedy/argmax)   vs 7 scripted          [--greedy ou --both-modes]
  - policy vs 7 random                              [--vs-random]
  - baselines : scripted vs 7 scripted (≈4.5 par symétrie), random vs 7 scripted  [--baselines]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from ..agent.benchmark import run_benchmark, write_report
from ..agent.checkpoint import load_policy
from ..agent.runner import EnvSpec
from ..agent.train_config import resolve_device

DEFAULT_COMBATNET = "reports/checkpoints/combatnet_v2_set17.pt"
# nom CLI -> nom EnvSpec.resolver
COMBAT_RESOLVERS = {"heuristic": "heuristic", "tick": "engine", "combatnet": "neural"}


def _training_table(log_path: Path, every: int = 1) -> str:
    rows = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r.get("type") != "bc" and "lobby" in r]  # BC / éval de départ : pas une itération PPO
    if not rows:
        return ""
    out = ["| Iteration | 누적 에피소드 | 로비 (L/F/S/R) | 학습 로비 내 learner 평균 등수 | 평가 vs scripted (등수 / Top-4) |",
           "|---:|---:|---|---:|---|"]
    for r in rows:
        if r["iteration"] % every and "eval_vs_scripted" not in r and r is not rows[-1]:
            continue
        lb = r["lobby"]
        ev = r.get("eval_vs_scripted")
        evs = f"{ev['mean_placement']:.2f} / {ev['top4_rate']:.0%}" if ev else ""
        out.append(f"| {r['iteration']} | {r['games_seen']} | {lb['learner']}/{lb['frozen']}/"
                   f"{lb['scripted']}/{lb['random']} | {r['learner_mean_placement']:.2f} | {evs} |")
    return "\n".join(out) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark PPO vs bots scriptés")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--games", type=int, default=200, help="parties par configuration")
    p.add_argument("--device", default="auto")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--seed", type=int, default=100_000, help="seeds d'éval (disjointes du train)")
    p.add_argument("--greedy", action="store_true", help="policy en argmax au lieu d'échantillonner")
    p.add_argument("--both-modes", action="store_true", help="évalue échantillonnage ET argmax")
    p.add_argument("--vs-random", action="store_true", help="ajoute policy vs 7 random")
    p.add_argument("--baselines", action="store_true", help="ajoute scripted/random vs 7 scripted")
    p.add_argument("--content", default=None, help="surcharge le contenu du checkpoint")
    p.add_argument("--resolver", default=None)
    p.add_argument("--combat-resolver", choices=sorted(COMBAT_RESOLVERS), default=None,
                   help="résolution des combats : heuristic (défaut d'entraînement), tick (vrai "
                        "moteur tick-by-tick) ou combatnet (surrogate neuronal) ; prime sur --resolver")
    p.add_argument("--surrogate", default=None, help="checkpoint CombatNet v1/v2 (pour combatnet ; défaut CombatNetV2)")
    p.add_argument("--fast-env", action=argparse.BooleanOptionalAction, default=True,
                   help="simule avec FastTftEnv (bit-exact, plus rapide ; défaut : oui)")
    p.add_argument("--train-log", default=None, help="train_log.jsonl à résumer dans le rapport")
    p.add_argument("--note", action="append", default=[])
    p.add_argument("--compare", action="append", default=[], metavar="LABEL=CKPT",
                   help="checkpoints supplémentaires à comparer (policy échantillonnée vs 7 scripted)")
    p.add_argument("--out-md", default="reports/benchmark_report.md")
    p.add_argument("--out-json", default="reports/benchmark_report.json")
    args = p.parse_args()

    device = resolve_device(args.device)
    policy, ck = load_policy(args.checkpoint, device)
    env_meta = dict(ck.get("env") or {})
    content = args.content or env_meta.get("content", "synthetic")
    resolver = args.resolver or env_meta.get("resolver", "default")
    if args.combat_resolver:
        resolver = COMBAT_RESOLVERS[args.combat_resolver]
    surrogate = args.surrogate or (ck.get("train_config") or {}).get("env", {}).get("surrogate")
    if args.combat_resolver == "combatnet" and not args.surrogate:
        surrogate = DEFAULT_COMBATNET  # CombatNetV2 entraîné sur le moteur tick
    surrogate = surrogate or "runs/surrogate/combatnet.pt"
    spec = EnvSpec(content=content, resolver=resolver, surrogate=surrogate, fast=args.fast_env)

    common = dict(num_workers=args.num_workers, num_envs=args.num_envs, seed=args.seed, device=device)
    configs = []
    modes = [False, True] if args.both_modes else [args.greedy]
    for det in modes:
        configs.append(("PPO " + ("greedy" if det else "sample"), dict(hero="policy", opponents="scripted", deterministic=det)))
    if args.vs_random:
        configs.append(("PPO " + ("greedy" if modes[-1] else "sample"),
                        dict(hero="policy", opponents="random", deterministic=modes[-1])))
    if args.baselines:
        configs.append(("Scripted (baseline)", dict(hero="scripted", opponents="scripted")))
        configs.append(("Random (baseline)", dict(hero="random", opponents="scripted")))

    results = []
    for label, kw in configs:
        t = time.time()
        r = run_benchmark(policy, spec, args.games, **kw, **common)
        r["label"] = label
        h = r["hero_stats"]
        print(f"{label:22s} vs {kw['opponents']:8s} : place {h['mean_placement']:.2f} "
              f"top4 {h['top4_rate']:.1%} win {h['win_rate']:.1%} survie {h['mean_survival_round']:.1f} "
              f"({r['n_games']} parties, {time.time() - t:.0f}s)", flush=True)
        results.append(r)

    comparisons = []
    for item in args.compare:
        label, _, path = item.partition("=")
        pol_c, ck_c = load_policy(path, device)
        r = run_benchmark(pol_c, spec, args.games, hero="policy", opponents="scripted",
                          deterministic=False, **common)
        h = r["hero_stats"]
        reward_c = (ck_c.get("train_config") or {}).get("reward", {})
        comparisons.append({"label": label, "checkpoint": path, "games_seen": ck_c.get("games_seen"),
                            "reward": reward_c, **{k: h[k] for k in
                            ("mean_placement", "top4_rate", "win_rate", "mean_survival_round")}})
        print(f"[compare] {label:18s} : place {h['mean_placement']:.2f} top4 {h['top4_rate']:.1%} "
              f"win {h['win_rate']:.1%}", flush=True)

    report = {
        "meta": {
            "generated": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "checkpoint": str(args.checkpoint),
            "iteration": ck.get("iteration"),
            "games_seen": ck.get("games_seen"),
            "env": {"content": content, "resolver": resolver,
                    **({"surrogate": surrogate} if resolver == "neural" else {})},
            "n_games": args.games,
            "reward": (ck.get("train_config") or {}).get("reward"),
            "torch": torch.__version__,
        },
        "results": results,
        "notes": args.note,
        "comparisons": comparisons,
    }
    if args.train_log and Path(args.train_log).exists():
        report["training"] = _training_table(Path(args.train_log))
    write_report(report, args.out_md, args.out_json)
    print(f"rapport : {args.out_md} · {args.out_json}")


if __name__ == "__main__":
    main()

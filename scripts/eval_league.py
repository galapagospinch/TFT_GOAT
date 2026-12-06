"""Évaluation croisée de ligue : lobbies mixtes 8 joueurs + round robin 4v4 + Elo.

    .venv/bin/python -m scripts.eval_league \
        --model selfplay=runs/selfplay_league/policy_final.pt \
        --model mlp_ft=reports/checkpoints/integrated_mlp_ft_set17.pt \
        --model attention=reports/checkpoints/integrated_attention_bc_set17.pt \
        --mixed-games 1000 --rr-games 200 --vs-scripted-games 1000 --out reports/league

Le bot scripté est toujours inclus (label `scripted`, ancre Elo = 1000). Politiques échantillonnées
(comme l'éval principale). Formats :
- **mixed** : lobby de 8 = 8/n sièges par modèle (n modèles) ; si n ne divise pas 8, les sièges
  restants tournent entre modèles (`mixed_rotations`, même nombre total de sièges par modèle) ;
- **round robin** : chaque paire de modèles en 4v4, `--rr-games` parties par paire ;
- **vs scripted** (optionnel) : 1 siège du modèle contre 7 bots, mêmes seeds que les rapports
  précédents (100000…) pour comparer au 3.09.
Elo = Bradley–Terry sur tous les duels par paire des formats mixed + round robin (agent/league_eval.py).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from tft_goat.agent.benchmark import run_benchmark
from tft_goat.agent.checkpoint import load_policy
from tft_goat.agent.collect import FrozenPool, play_games
from tft_goat.agent.league_eval import (
    SCRIPTED,
    elo_with_ci,
    lobby_for,
    mixed_rotations,
    pairwise_wins,
    placement_stats,
    round_robin_pairs,
    seat_labels,
)
from tft_goat.agent.reward import RewardConfig
from tft_goat.agent.runner import EnvSpec
from tft_goat.agent.vec import make_vec_runner


def play_format(vec, pool, policy_labels, counts, n_games, seed, device):
    lobby, fids = lobby_for(counts, policy_labels)
    _, st = play_games(vec, None, n_games, lambda _i: lobby, device=device, seed=seed,
                       frozen_pool=pool, record=False, frozen_ids_fn=lambda _i, _lb: fids)
    return [seat_labels(ep, policy_labels) for ep in st.episodes], st.episodes


def _fmt_stats(stats: dict, labels: list[str]) -> list[str]:
    L = ["| 모델 | 좌석 수 | 평균 등수 (±SE) | Top-4 | 1등 | 8등 |", "|---|---:|---:|---:|---:|---:|"]
    for lb in sorted(labels, key=lambda x: stats[x]["mean_placement"]):
        s = stats[lb]
        L.append(f"| {lb} | {s['n']} | {s['mean_placement']:.2f} ± {s['se']:.2f} | "
                 f"{s['top4_rate']:.1%} | {s['win_rate']:.1%} | {s['placement_hist']['8'] / s['n']:.1%} |")
    return L


def render_markdown(res: dict) -> str:
    labels = res["labels"]
    L = ["# 리그 교차 평가", ""]
    m = res["meta"]
    L.append(f"- 모델: " + ", ".join(f"`{lb}` = `{m['models'].get(lb, '스크립트 봇')}`" for lb in labels))
    L.append(f"- 환경: content `{m['env']['content']}`, resolver `{m['env']['resolver']}`, fast env · "
             f"정책 샘플링 · 소요 {m['seconds']:.0f}초")
    L.append("")
    L.append("## Elo (Bradley–Terry, 혼합 + 라운드 로빈 전체 duel, 스크립트 봇 = 1000)\n")
    L.append("| 모델 | Elo | 95% CI (bootstrap) |")
    L.append("|---|---:|---|")
    for lb in sorted(labels, key=lambda x: -res["elo"][x]["elo"]):
        e = res["elo"][lb]
        L.append(f"| {lb} | {e['elo']:.0f} | {e['ci95'][0]:.0f} ~ {e['ci95'][1]:.0f} |")
    L.append("")
    L.append(f"## 8인 혼합 로비 ({res['mixed']['n_games']}판, 모델당 "
             f"{res['mixed']['seats_per_model']} 좌석)\n")
    L += _fmt_stats(res["mixed"]["stats"], labels)
    L.append("")
    if res.get("round_robin"):
        L.append(f"## 라운드 로빈 (4 대 4, 쌍당 {res['round_robin']['games_per_pair']}판)\n")
        L.append("| A | B | A 평균 등수 | B 평균 등수 | A Top-4 | B Top-4 | A 1등 | B 1등 | A의 duel 승률 |")
        L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for p in res["round_robin"]["pairs"]:
            a, b = p["a"], p["b"]
            sa, sb = p["stats"][a], p["stats"][b]
            L.append(f"| {a} | {b} | {sa['mean_placement']:.2f} | {sb['mean_placement']:.2f} | "
                     f"{sa['top4_rate']:.1%} | {sb['top4_rate']:.1%} | {sa['win_rate']:.1%} | "
                     f"{sb['win_rate']:.1%} | {p['duel_win_rate_a']:.1%} |")
        L.append("")
    L.append("## Duel 승률 행렬 (행 모델이 열 모델보다 높은 등수로 끝난 비율, 전 형식 합산)\n")
    L.append("| | " + " | ".join(labels) + " |")
    L.append("|---|" + "---:|" * len(labels))
    W = np.array(res["pairwise_wins"])
    for i, lb in enumerate(labels):
        cells = []
        for j in range(len(labels)):
            n = W[i, j] + W[j, i]
            cells.append("—" if i == j or not n else f"{W[i, j] / n:.1%}")
        L.append(f"| {lb} | " + " | ".join(cells) + " |")
    L.append("")
    if res.get("vs_scripted"):
        L.append("## 1 대 7 스크립트 봇 (기존 3.09등 평가와 같은 시드)\n")
        L.append("| 모델 | 판수 | 평균 등수 (±SE) | Top-4 | 1등 |")
        L.append("|---|---:|---:|---:|---:|")
        for lb, h in res["vs_scripted"].items():
            se = h["placement_std"] / np.sqrt(h["n"])
            L.append(f"| {lb} | {h['n']} | {h['mean_placement']:.2f} ± {se:.2f} | "
                     f"{h['top4_rate']:.1%} | {h['win_rate']:.1%} |")
        L.append("")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, metavar="LABEL=CKPT")
    ap.add_argument("--mixed-games", type=int, default=1000)
    ap.add_argument("--rr-games", type=int, default=200, help="parties par paire (0 = pas de RR)")
    ap.add_argument("--vs-scripted-games", type=int, default=0)
    ap.add_argument("--vs-scripted-models", default=None, help="labels séparés par des virgules (défaut : tous)")
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--num-workers", type=int, default=3)
    ap.add_argument("--num-envs", type=int, default=48)
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=5_000_000)
    ap.add_argument("--content", default="real")
    ap.add_argument("--resolver", default="heuristic")
    ap.add_argument("--out", default="reports/league")
    args = ap.parse_args()

    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.seed)
    env_spec = EnvSpec(content=args.content, resolver=args.resolver, fast=True)
    probe = env_spec.make()
    models: dict[str, str] = {}
    pool = FrozenPool(max_size=64)
    for spec in args.model:
        label, path = spec.split("=", 1)
        if label == SCRIPTED:
            raise ValueError("label réservé : scripted")
        pol, _ = load_policy(path, "cpu", env=probe)
        pool.policies.append(pol)  # pas de deepcopy : politiques d'éval déjà figées
        models[label] = path
    del probe
    policy_labels = list(models)
    labels = policy_labels + [SCRIPTED]

    t0 = time.time()
    vec = make_vec_runner(args.num_envs, args.num_workers, env_spec, RewardConfig())
    all_games: list = []
    res: dict = {"labels": labels}
    try:
        # n modèles ne divisant pas 8 (ex. 5 policies + scripted) : rotation équitable des sièges
        rots = mixed_rotations(labels)
        games = []
        for k, counts in enumerate(rots):
            n_k = args.mixed_games // len(rots) + (k < args.mixed_games % len(rots))
            g, _ = play_format(vec, pool, policy_labels, counts, n_k, args.seed + k * 100_000, "cpu")
            games += g
        all_games += games
        res["mixed"] = {"n_games": len(games), "rotations": rots,
                        "seats_per_model": round(8 / len(labels), 2),
                        "stats": placement_stats(games, labels)}
        print(f"mixed : {len(games)} parties ({time.time() - t0:.0f}s)", flush=True)
        if args.rr_games:
            pairs = []
            for k, (a, b) in enumerate(round_robin_pairs(labels)):
                g, _ = play_format(vec, pool, policy_labels, {a: 4, b: 4}, args.rr_games,
                                   args.seed + 1_000_000 + k * 10_000, "cpu")
                all_games += g
                W = pairwise_wins(g, [a, b])
                pairs.append({"a": a, "b": b, "n_games": len(g), "stats": placement_stats(g, [a, b]),
                              "duel_win_rate_a": float(W[0, 1] / max(1, W.sum()))})
                print(f"RR {a} vs {b} : {len(g)} parties ({time.time() - t0:.0f}s)", flush=True)
            res["round_robin"] = {"games_per_pair": args.rr_games, "pairs": pairs}
    finally:
        vec.close()
    res["total_league_games"] = len(all_games)
    res["pairwise_wins"] = pairwise_wins(all_games, labels).tolist()
    res["elo"] = elo_with_ci(all_games, labels, SCRIPTED, n_boot=args.bootstrap, seed=args.seed)
    if args.vs_scripted_games:
        wanted = args.vs_scripted_models.split(",") if args.vs_scripted_models else policy_labels
        res["vs_scripted"] = {}
        for lb in wanted:
            pol = pool.policies[policy_labels.index(lb)]
            ev = run_benchmark(pol, env_spec, args.vs_scripted_games, hero="policy", opponents="scripted",
                               num_workers=args.num_workers, num_envs=args.num_envs, seed=100_000)
            res["vs_scripted"][lb] = ev["hero_stats"]
            print(f"vs scripted {lb} : {ev['hero_stats']['mean_placement']:.2f} ({time.time() - t0:.0f}s)",
                  flush=True)
    res["meta"] = {"models": models, "env": {"content": args.content, "resolver": args.resolver},
                   "seconds": time.time() - t0, "seed": args.seed}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_league.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    md = render_markdown(res)
    (out / "eval_league.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()

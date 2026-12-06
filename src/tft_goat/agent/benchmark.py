"""Benchmark automatique : un « héros » (policy, scripté ou aléatoire) contre 7 adversaires.

Métriques par type de siège :
- placement moyen (1..8), taux de Top-4, taux de victoire (1er), distribution des places ;
- round de survie moyen (round d'élimination ; le vainqueur = dernier round joué) ;
- par stage (2, 3, 4, 5, 6, 7+) : or moyen en fin de planification, niveau moyen, rerolls
  moyens par round.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..env.rounds import stage_of
from .collect import play_games
from .reward import RewardConfig
from .runner import EnvSpec, LobbySpec
from .vec import make_vec_runner

STAGE_BUCKETS = ("1", "2", "3", "4", "5", "6", "7+")


def _bucket(stage: int) -> str:
    return "7+" if stage >= 7 else str(stage)


def summarize(episodes: list[dict], kind: str) -> dict:
    """Agrège les stats de tous les sièges de type `kind` sur les épisodes."""
    placements, survival = [], []
    per_stage: dict[str, dict[str, list[float]]] = {b: {"gold": [], "level": [], "rerolls": []}
                                                     for b in STAGE_BUCKETS}
    for ep in episodes:
        for info in ep["seats"].values():
            if info["kind"] != kind:
                continue
            placements.append(info["placement"])
            survival.append(info["death_round"])
            for r in info.get("rounds", []):
                b = per_stage[_bucket(r.get("stage", stage_of(r["round"])))]
                b["gold"].append(r["gold"])
                b["level"].append(r["level"])
                b["rerolls"].append(r["rerolls"])
    if not placements:
        return {"n": 0}
    arr = np.array(placements)
    return {
        "n": int(len(arr)),
        "mean_placement": float(arr.mean()),
        "placement_std": float(arr.std()),
        "top4_rate": float((arr <= 4).mean()),
        "win_rate": float((arr == 1).mean()),
        "placement_hist": {str(k): int((arr == k).sum()) for k in range(1, 9)},
        "mean_survival_round": float(np.mean(survival)),
        "mean_survival_stage": float(np.mean([stage_of(r) for r in survival])),
        "per_stage": {
            b: {k: (float(np.mean(v)) if v else None) for k, v in d.items()}
            | {"rounds": len(d["gold"])}
            for b, d in per_stage.items()
        },
    }


def run_benchmark(
    policy,
    env_spec: EnvSpec,
    n_games: int = 100,
    *,
    hero: str = "policy",  # policy | scripted | random
    opponents: str = "scripted",  # scripted | random
    deterministic: bool = False,
    num_workers: int = 0,
    num_envs: int = 8,
    seed: int = 100_000,
    device: str = "cpu",
) -> dict:
    opp = {"scripted": 0, "random": 0}
    opp[opponents] = 7
    hero_kind = {"policy": "learner", "scripted": "scripted", "random": "random"}[hero]
    counts = dict(opp)
    if hero_kind == "learner":
        lobby = LobbySpec(learner=1, **counts)
    else:
        counts[hero_kind] = counts.get(hero_kind, 0) + 1
        lobby = LobbySpec(learner=0, **counts)
    vec = make_vec_runner(min(num_envs, n_games), num_workers, env_spec, RewardConfig(), track_stats=True)
    t0 = time.time()
    try:
        _, stats = play_games(vec, policy if hero_kind == "learner" else None, n_games,
                              lambda _i: lobby, device=device, seed=seed, record=False,
                              deterministic=deterministic)
    finally:
        vec.close()
    elapsed = time.time() - t0
    out = {
        "hero": hero,
        "opponents": opponents,
        "deterministic": deterministic,
        "n_games": stats.n_games,
        "seconds": elapsed,
        "hero_stats": summarize(stats.episodes, hero_kind),
        "opponent_stats": summarize(stats.episodes, opponents),
    }
    if hero_kind == opponents:  # ex. scripted vs scripted : les 8 sièges sont « le héros »
        out["opponent_stats"] = out["hero_stats"]
    return out


# --------------------------------------------------------------------------- rapport
def _fmt(v, nd=2):
    return "—" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def render_markdown(report: dict) -> str:
    L: list[str] = []
    meta = report["meta"]
    L.append("# 벤치마크: PPO vs 스크립트 봇\n")
    L.append(f"- 생성 시각: {meta['generated']}")
    L.append(f"- 체크포인트: `{meta['checkpoint']}` (iteration {meta.get('iteration')}, "
             f"학습 에피소드 {meta.get('games_seen')}판)")
    L.append(f"- 환경: 컨텐츠 `{meta['env']['content']}`, resolver `{meta['env']['resolver']}`")
    L.append(f"- 구성당 {meta['n_games']}판 · 평가 시드는 학습 시드와 겹치지 않음 · 주인공 좌석은 매 판 무작위\n")
    L.append("## 요약 (주인공 1석 vs 상대 7석)\n")
    L.append("| 주인공 | 상대 | 모드 | 판수 | 평균 등수 | Top-4 | 1등 | 평균 생존 라운드 |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|")
    for r in report["results"]:
        h = r["hero_stats"]
        mode = "greedy" if r["deterministic"] else ("sample" if r["hero"] == "policy" else "—")
        L.append(f"| {r['label']} | {r['opponents']} ×7 | {mode} | {r['n_games']} | "
                 f"{_fmt(h['mean_placement'])} | {h['top4_rate']:.1%} | {h['win_rate']:.1%} | "
                 f"{_fmt(h['mean_survival_round'], 1)} |")
    L.append("\n기준: 상대 7명과 실력이 같은 플레이어의 기댓값은 평균 4.50등, Top-4 50%, 1등 12.5%이다. "
             "베이스라인 행(scripted vs scripted)은 8석 전체를 집계한 값이다.\n")
    L.append("## 등수 분포 (판수)\n")
    L.append("| 주인공 | 상대 | " + " | ".join(str(k) for k in range(1, 9)) + " |")
    L.append("|---|---|" + "---:|" * 8)
    for r in report["results"]:
        h = r["hero_stats"]["placement_hist"]
        L.append(f"| {r['label']} | {r['opponents']} | " + " | ".join(str(h[str(k)]) for k in range(1, 9)) + " |")
    L.append("\n## 스테이지별 운영 프로필 (라운드당 평균, 준비 단계 종료 시점)\n")
    for r in report["results"]:
        L.append(f"### {r['label']} vs {r['opponents']}\n")
        L.append("| 스테이지 | 골드 (주인공) | 레벨 (주인공) | 리롤/라운드 (주인공) | 골드 (상대) | 레벨 (상대) | 리롤/라운드 (상대) |")
        L.append("|---|---:|---:|---:|---:|---:|---:|")
        hs, os_ = r["hero_stats"]["per_stage"], r["opponent_stats"].get("per_stage", {})
        for b in STAGE_BUCKETS:
            h, o = hs[b], os_.get(b, {})
            if not h["rounds"] and not o.get("rounds"):
                continue
            L.append(f"| {b} | {_fmt(h['gold'], 1)} | {_fmt(h['level'])} | {_fmt(h['rerolls'])} | "
                     f"{_fmt(o.get('gold'), 1)} | {_fmt(o.get('level'))} | {_fmt(o.get('rerolls'))} |")
        L.append("")
    if report.get("comparisons"):
        L.append("## 보상 설정별 실험 비교 (policy 샘플링 vs scripted 7명, 같은 평가 시드)\n")
        L.append("| 실험 | 학습 에피소드 | 보상 가중치 (0 아닌 항) | 평균 등수 | Top-4 | 1등 | 생존 라운드 |")
        L.append("|---|---:|---|---:|---:|---:|---:|")
        for c in report["comparisons"]:
            w = ", ".join(f"{k}={v:g}" for k, v in (c.get("reward") or {}).items() if v)
            L.append(f"| {c['label']} | {c.get('games_seen')} | {w} | {c['mean_placement']:.2f} | "
                     f"{c['top4_rate']:.1%} | {c['win_rate']:.1%} | {c['mean_survival_round']:.1f} |")
        L.append("")
    if report.get("training"):
        L.append("## 학습 이력\n")
        L.append(report["training"])
    if report.get("notes"):
        L.append("## 비고\n")
        L.extend(f"- {n}" for n in report["notes"])
    return "\n".join(L) + "\n"


def write_report(report: dict, md_path: str | Path, json_path: str | Path) -> None:
    md_path, json_path = Path(md_path), Path(json_path)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")

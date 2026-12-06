"""Courbes d'apprentissage du rapport reports/attention_kl_report.md (BC -> PPO).
Nécessite matplotlib (hors dépendances du projet : `.venv/bin/pip install matplotlib`).

  .venv/bin/python -m scripts.plot_attention_kl --out reports/attention_kl/learning_curve.png \
      --run "baseline (sans KL)=reports/train_logs/integrated_attn.jsonl" \
      --run "v1 β0.5=reports/train_logs/attention_kl_v1_strong.jsonl" ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load(path: str) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="append", required=True, metavar="LABEL=JSONL")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    fig, ax = plt.subplots(3, 1, figsize=(10, 11), sharex=True)
    for spec in a.run:
        label, path = spec.split("=", 1)
        rows = load(path)
        its = [r for r in rows if "lobby" in r]
        g = [r["games_seen"] for r in its]
        line, = ax[0].plot(g, [r["learner_mean_placement"] for r in its], label=label, lw=1.2)
        ev = [r for r in rows if "eval_vs_scripted" in r]
        ax[1].plot([r["games_seen"] for r in ev], [r["eval_vs_scripted"]["mean_placement"] for r in ev],
                   "o-", color=line.get_color(), label=label)
        ax[2].plot(g, [r.get("entropy", float("nan")) for r in its], color=line.get_color(), label=label)
    ax[0].set_ylabel("learner place (train lobby)")
    ax[1].set_ylabel("eval vs 7 scripted (128-64 games)")
    ax[2].set_ylabel("policy entropy")
    ax[2].set_xlabel("PPO games")
    for x in ax[:2]:
        x.invert_yaxis()
    ax[1].axhline(3.0, ls="--", c="grey", lw=0.8)
    ax[1].axhline(4.5, ls=":", c="grey", lw=0.8)
    for x in ax:
        x.grid(alpha=0.3)
        x.legend(fontsize=8)
    fig.suptitle("Attention BC -> PPO: learning curves (lower place = better)")
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=110)
    print(a.out)


if __name__ == "__main__":
    main()

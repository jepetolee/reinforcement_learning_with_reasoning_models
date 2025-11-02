"""Plot graphs from results JSON produced by BombeRLeWorld --save-stats.

Usage:
  python -m bomberman_rl.plot_results /path/to/results.json

Outputs PNGs next to the JSON file:
  - <name>_scores.png         : Total score per agent (bar)
  - <name>_agent_stats.png    : Coins/Kills/Suicides per agent (grouped bar)
  - <name>_round_steps.png    : Steps per round (line)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any

import matplotlib

# Use non-interactive backend for headless/SSH environments
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load_results(path: Path) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def plot_scores(path: Path, data: Dict[str, Any]) -> Path:
    by_agent = data.get("by_agent", {})
    agents = list(by_agent.keys())
    scores = [by_agent[a].get("score", 0) for a in agents]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(agents, scores, color="#4C78A8")
    ax.set_title("Total Score per Agent")
    ax.set_ylabel("Score")
    ax.set_xlabel("Agent")
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    fig.tight_layout()

    out = path.with_name(path.stem + "_scores.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_agent_stats(path: Path, data: Dict[str, Any]) -> Path:
    by_agent = data.get("by_agent", {})
    agents = list(by_agent.keys())
    metrics = ["coins", "kills", "suicides"]
    values = {m: [by_agent[a].get(m, 0) for a in agents] for m in metrics}

    x = range(len(agents))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 4))
    colors = {"coins": "#59A14F", "kills": "#F28E2B", "suicides": "#E15759"}
    for i, m in enumerate(metrics):
        ax.bar([xi + (i - 1) * width for xi in x], values[m], width, label=m.capitalize(), color=colors[m])

    ax.set_xticks(list(x))
    ax.set_xticklabels(agents)
    ax.set_title("Agent Stats (Totals)")
    ax.set_ylabel("Count")
    ax.set_xlabel("Agent")
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend()
    fig.tight_layout()

    out = path.with_name(path.stem + "_agent_stats.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_round_steps(path: Path, data: Dict[str, Any]) -> Path:
    by_round = data.get("by_round", {})
    # Sort rounds by their numeric order if possible, else by key
    # Keys look like "Round 01 (2025-...)"; we'll extract the number best-effort
    def round_index(k: str) -> int:
        try:
            parts = k.split()
            for i, p in enumerate(parts):
                if p.lower().startswith("round") and i + 1 < len(parts):
                    return int(parts[i + 1])
        except Exception:
            pass
        return 0

    items = sorted(by_round.items(), key=lambda kv: round_index(kv[0]))
    if not items:
        return path.with_name(path.stem + "_round_steps.png")

    rounds = [k for k, _ in items]
    steps = [v.get("steps", 0) for _, v in items]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(1, len(steps) + 1), steps, marker="o", color="#B07AA1")
    ax.set_title("Steps per Round")
    ax.set_xlabel("Round")
    ax.set_ylabel("Steps")
    ax.grid(True, linestyle=":", alpha=0.4)
    fig.tight_layout()

    out = path.with_name(path.stem + "_round_steps.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot graphs from BombeRLeWorld results JSON")
    parser.add_argument("results_json", type=Path, help="Path to results JSON produced by --save-stats")
    args = parser.parse_args()

    data = load_results(args.results_json)
    out1 = plot_scores(args.results_json, data)
    out2 = plot_agent_stats(args.results_json, data)
    out3 = plot_round_steps(args.results_json, data)

    print("Saved:")
    print(out1)
    print(out2)
    print(out3)


if __name__ == "__main__":
    main()



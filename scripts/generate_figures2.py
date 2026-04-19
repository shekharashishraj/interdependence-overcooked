#!/usr/bin/env python3
"""
Merge results/all_levels_results.csv with results/level6_results.csv and write
comparison figures to results/figures2/ (matplotlib + pandas only).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent
ALL_LEVELS = REPO_ROOT / "results" / "all_levels_results.csv"
LEVEL6 = REPO_ROOT / "results" / "level6_results.csv"
OUT_DIR = REPO_ROOT / "results" / "figures2"


def main() -> None:
    df_main = pd.read_csv(ALL_LEVELS)
    df_l6 = pd.read_csv(LEVEL6)

    # Same columns expected; concat for comparison plots
    df = pd.concat([df_main, df_l6], ignore_index=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "combined_levels_l1_l2_l3_l6.csv", index=False)

    level_order = ["level_1", "level_2", "level_3", "level_6"]
    df["level"] = pd.Categorical(df["level"], categories=level_order, ordered=True)

    metrics = [
        "metric_constructive",
        "metric_total_interdependencies",
        "metric_total_triggered_placements",
        "metric_interdependence_density",
        "metric_accepted_dependency_rate",
    ]

    # ---- Fig 1: mean metrics by level (includes L6) ----
    means = df.groupby("level", observed=True)[metrics].mean()
    fig, ax = plt.subplots(figsize=(12, 6))
    means.plot(kind="bar", ax=ax, width=0.85)
    ax.set_title("Mean interdependence metrics by level (L1–L3 + L6)")
    ax.set_xlabel("Level")
    ax.set_ylabel("Mean value")
    ax.legend(title="Metric", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.xticks(rotation=0)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig1_level_metric_means_with_l6.png", dpi=200)
    plt.close(fig)

    # ---- Fig 2: accepted dependency rate by level (box + strip for L6 n=1) ----
    fig, ax = plt.subplots(figsize=(9, 6))
    data = [df[df["level"] == lvl]["metric_accepted_dependency_rate"].values for lvl in level_order]
    ax.boxplot(data, tick_labels=level_order, showfliers=True)
    for i, lvl in enumerate(level_order, start=1):
        vals = df[df["level"] == lvl]["metric_accepted_dependency_rate"].values
        ax.scatter(
            [i] * len(vals),
            vals,
            alpha=0.6,
            s=40,
            color="black",
            zorder=3,
        )
    ax.set_title("Accepted dependency rate by level (L1–L3 + L6)")
    ax.set_xlabel("Level")
    ax.set_ylabel("metric_accepted_dependency_rate")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig2_accept_rate_by_level_with_l6.png", dpi=200)
    plt.close(fig)

    # ---- Fig 3: constructive vs total interdependencies (all episodes) ----
    fig, ax = plt.subplots(figsize=(10, 7))
    for lvl in level_order:
        sub = df[df["level"] == lvl]
        ax.scatter(
            sub["metric_total_interdependencies"],
            sub["metric_constructive"],
            label=lvl,
            alpha=0.75,
            s=55,
        )
    ax.set_title("Constructive vs total interdependencies (L1–L3 + L6)")
    ax.set_xlabel("metric_total_interdependencies")
    ax.set_ylabel("metric_constructive")
    ax.legend(title="Level")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig3_constructive_vs_total_with_l6.png", dpi=200)
    plt.close(fig)

    # ---- Fig 4: looping / irrelevant means by level ----
    extra = df.groupby("level", observed=True)[["metric_looping", "metric_irrelevant"]].mean()
    fig, ax = plt.subplots(figsize=(10, 5))
    extra.plot(kind="bar", ax=ax)
    ax.set_title("Mean looping & irrelevant counts by level (L1–L3 + L6)")
    ax.set_xlabel("Level")
    ax.set_ylabel("Mean count")
    plt.xticks(rotation=0)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig4_looping_irrelevant_means_with_l6.png", dpi=200)
    plt.close(fig)

    print(f"Wrote figures and combined CSV under: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()

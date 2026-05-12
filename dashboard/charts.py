"""
Analytics Charts — Matplotlib visualizations for standalone reports.
Run separately from the main pipeline or after processing.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from pathlib import Path


SHOT_COLORS = {
    "forehand": "#2ECC71",
    "backhand": "#E74C3C",
    "smash":    "#E67E22",
    "volley":   "#3498DB",
    "lob":      "#9B59B6",
    "serve":    "#1ABC9C"
}


def plot_shot_distribution(report: dict, save_path: str = None):
    """Pie chart + bar chart of shot distribution."""
    dist = report.get("shot_distribution", {})
    if not dist:
        print("No distribution data")
        return

    labels = list(dist.keys())
    counts = [dist[k]["count"] for k in labels]
    pcts = [dist[k]["percentage"] for k in labels]
    colors = [SHOT_COLORS.get(k, "#95a5a6") for k in labels]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor("#0D1117")
    for ax in [ax1, ax2]:
        ax.set_facecolor("#161B22")

    # Pie chart
    wedges, texts, autotexts = ax1.pie(
        counts, labels=labels, autopct="%1.1f%%",
        colors=colors, startangle=90,
        wedgeprops=dict(edgecolor='#0D1117', linewidth=2),
        textprops=dict(color="white", fontsize=11)
    )
    for at in autotexts:
        at.set_color("white")
        at.set_fontsize(10)

    ax1.set_title("Shot Type Distribution",
                   color="white", fontsize=14, pad=15)

    # Bar chart
    bars = ax2.bar(labels, counts, color=colors, edgecolor="#0D1117",
                    linewidth=1.5, width=0.6)
    ax2.set_xlabel("Shot Type", color="white", fontsize=11)
    ax2.set_ylabel("Count", color="white", fontsize=11)
    ax2.set_title("Shot Frequency", color="white", fontsize=14)
    ax2.tick_params(colors="white")
    ax2.spines["bottom"].set_color("#30363D")
    ax2.spines["left"].set_color("#30363D")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for bar, count in zip(bars, counts):
        ax2.text(bar.get_x() + bar.get_width() / 2.,
                  bar.get_height() + 0.3, str(count),
                  ha='center', va='bottom', color='white', fontsize=11)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight',
                     facecolor=fig.get_facecolor())
        print(f"Chart saved: {save_path}")
    else:
        plt.show()
    plt.close()


def plot_shot_timeline(report: dict, save_path: str = None):
    """Timeline of shots over video duration."""
    timeline = report.get("timeline", [])
    if not timeline:
        return

    df = pd.DataFrame(timeline)

    fig, ax = plt.subplots(figsize=(16, 5))
    fig.patch.set_facecolor("#0D1117")
    ax.set_facecolor("#161B22")

    shot_types = df["shot_type"].unique()
    y_positions = {shot: i for i, shot in enumerate(shot_types)}

    for _, row in df.iterrows():
        y = y_positions[row["shot_type"]]
        color = SHOT_COLORS.get(row["shot_type"], "#95a5a6")
        size = max(50, row["confidence"] * 200)
        ax.scatter(row["timestamp"], y, color=color,
                    s=size, alpha=0.85, zorder=3)

    ax.set_yticks(list(y_positions.values()))
    ax.set_yticklabels(list(y_positions.keys()), color="white", fontsize=11)
    ax.set_xlabel("Time (seconds)", color="white", fontsize=11)
    ax.set_title("Shot Timeline", color="white", fontsize=14, pad=15)
    ax.tick_params(colors="white")
    ax.grid(axis='x', color='#30363D', linestyle='--', alpha=0.5)
    ax.spines["bottom"].set_color("#30363D")
    ax.spines["left"].set_color("#30363D")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    patches = [mpatches.Patch(color=SHOT_COLORS.get(s, "#95a5a6"), label=s)
                for s in shot_types]
    ax.legend(handles=patches, loc='upper right',
               facecolor='#161B22', edgecolor='#30363D',
               labelcolor='white', fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight',
                     facecolor=fig.get_facecolor())
    else:
        plt.show()
    plt.close()


def plot_player_comparison(report: dict, save_path: str = None):
    """Side-by-side player shot type comparison."""
    player_stats = report.get("player_stats", {})
    if len(player_stats) < 2:
        print("Need at least 2 players for comparison")
        return

    players = list(player_stats.keys())
    all_shots = set()
    for p in players:
        all_shots.update(player_stats[p].get("shot_types", {}).keys())
    all_shots = sorted(all_shots)

    x = np.arange(len(all_shots))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("#0D1117")
    ax.set_facecolor("#161B22")

    colors_p = ["#F39C12", "#2980B9"]
    for i, (player, color) in enumerate(zip(players, colors_p)):
        shot_types = player_stats[player].get("shot_types", {})
        counts = [shot_types.get(s, 0) for s in all_shots]
        offset = (i - 0.5) * width
        bars = ax.bar(x + offset, counts, width, label=player,
                       color=color, edgecolor="#0D1117", linewidth=1.5)
        for bar, count in zip(bars, counts):
            if count > 0:
                ax.text(bar.get_x() + bar.get_width() / 2.,
                         bar.get_height() + 0.1, str(count),
                         ha='center', va='bottom',
                         color='white', fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(all_shots, color="white", fontsize=11)
    ax.set_ylabel("Shot Count", color="white", fontsize=11)
    ax.set_title("Player Shot Comparison", color="white", fontsize=14)
    ax.tick_params(colors="white")
    ax.legend(facecolor='#161B22', edgecolor='#30363D',
               labelcolor='white', fontsize=10)
    ax.spines["bottom"].set_color("#30363D")
    ax.spines["left"].set_color("#30363D")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight',
                     facecolor=fig.get_facecolor())
    else:
        plt.show()
    plt.close()
"""Phase 6: analysis charts."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils import CHARTS_DIR, OUTPUTS_DIR, PROCESSED_DIR, ensure_dirs

sns.set_theme(style="whitegrid", context="talk")


def _save(fig: plt.Figure, name: str) -> Path:
    path = CHARTS_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def run_visualization() -> None:
    ensure_dirs()
    table = pd.read_csv(OUTPUTS_DIR / "predicted_table.csv")
    detailed = pd.read_csv(OUTPUTS_DIR / "predicted_table_detailed.csv")
    probs = pd.read_csv(OUTPUTS_DIR / "outcome_probabilities.csv")
    prog = pd.read_csv(OUTPUTS_DIR / "points_progression.csv")
    monthly = pd.read_csv(OUTPUTS_DIR / "monthly_wdl.csv")
    boot = pd.read_csv(OUTPUTS_DIR / "golden_boot_prediction.csv")
    assist = pd.read_csv(OUTPUTS_DIR / "assist_prediction.csv")
    feat = pd.read_csv(PROCESSED_DIR / "team_features.csv")

    # 1) Points progression (top 6 + bottom 3 for readability)
    top6 = table.head(6)["team"].tolist()
    bot3 = table.tail(3)["team"].tolist()
    fig, ax = plt.subplots(figsize=(12, 6))
    for team in top6 + bot3:
        ax.plot(prog["matchday"], prog[team], label=team, linewidth=2)
    ax.set_xlabel("Matchday")
    ax.set_ylabel("Expected points")
    ax.set_title("Points progression (simulated average)")
    ax.legend(fontsize=8, ncol=2)
    _save(fig, "points_progression.png")

    # 2) Monthly W/D/L for title favourite
    fav = table.iloc[0]["team"]
    m = monthly[monthly["team"] == fav].sort_values("month")
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(m))
    ax.bar(x - 0.25, m["W"], width=0.25, label="W")
    ax.bar(x, m["D"], width=0.25, label="D")
    ax.bar(x + 0.25, m["L"], width=0.25, label="L")
    ax.set_xticks(x)
    ax.set_xticklabels(m["month"])
    ax.set_title(f"Monthly expected W/D/L — {fav}")
    ax.set_xlabel("Month")
    ax.legend()
    _save(fig, "monthly_wdl_favourite.png")

    # 3) Title race probs
    title = probs.nlargest(6, "title_prob")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=title, x="title_prob", y="team", hue="team", ax=ax, palette="Blues_r", legend=False)
    ax.set_xlabel("Title probability")
    ax.set_ylabel("")
    ax.set_title("Title race probability (top 6)")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    _save(fig, "title_race.png")

    # 4) Relegation probs
    rel = probs.nlargest(6, "relegation_prob")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=rel, x="relegation_prob", y="team", hue="team", ax=ax, palette="Reds_r", legend=False)
    ax.set_xlabel("Relegation probability")
    ax.set_ylabel("")
    ax.set_title("Relegation probability (highest 6)")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    _save(fig, "relegation_race.png")

    # 5) Golden boot
    top10 = boot.head(10)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=top10, x="pred_goals", y="player_name", ax=ax, color="#1b4f72")
    ax.set_xlabel("Predicted goals")
    ax.set_ylabel("")
    ax.set_title("Golden Boot race — top 10")
    _save(fig, "golden_boot.png")

    # 6) Assists
    top10a = assist.head(10)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=top10a, x="pred_assists", y="player_name", ax=ax, color="#196f3d")
    ax.set_xlabel("Predicted assists")
    ax.set_ylabel("")
    ax.set_title("Assist race — top 10")
    _save(fig, "assist_race.png")

    # 7) Attack vs Defense scatter
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(feat["adj_base_attack"], feat["adj_base_defense"], s=80, c="#2874a6")
    for _, r in feat.iterrows():
        ax.annotate(r["team"], (r["adj_base_attack"], r["adj_base_defense"]), fontsize=8, alpha=0.85)
    ax.set_xlabel("Adjusted attack strength (higher better)")
    ax.set_ylabel("Adjusted defense rate (lower better)")
    ax.set_title("Attack vs Defense strength")
    ax.invert_yaxis()
    _save(fig, "attack_vs_defense.png")

    # 8) Predicted table bar (points)
    fig, ax = plt.subplots(figsize=(11, 7))
    sns.barplot(data=table, x="Pts", y="team", ax=ax, orient="h", color="#5d6d7e")
    ax.set_title("Predicted final points")
    ax.set_xlabel("Points")
    ax.set_ylabel("")
    _save(fig, "predicted_points.png")

    print(f"Charts saved to {CHARTS_DIR}")
    print("\nPredicted table:")
    print(table.to_string(index=False))


if __name__ == "__main__":
    run_visualization()

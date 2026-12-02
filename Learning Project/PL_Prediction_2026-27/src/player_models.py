"""Phase 5: Golden Boot and Top Assist predictions."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.utils import OUTPUTS_DIR, PROCESSED_DIR, ensure_dirs

POSITION_MAP = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}


def run_player_models() -> tuple[pd.DataFrame, pd.DataFrame]:
    ensure_dirs()
    players = pd.read_csv(PROCESSED_DIR / "fpl_players.csv")
    feat = pd.read_csv(PROCESSED_DIR / "team_features.csv")
    injuries = pd.read_csv(PROCESSED_DIR / "injuries.csv")
    table = pd.read_csv(OUTPUTS_DIR / "predicted_table.csv")

    df = players.copy()
    df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce").fillna(0)
    df["goals_scored"] = pd.to_numeric(df["goals_scored"], errors="coerce").fillna(0)
    df["assists"] = pd.to_numeric(df["assists"], errors="coerce").fillna(0)
    df["form"] = pd.to_numeric(df["form"], errors="coerce").fillna(0)
    df["expected_goals"] = pd.to_numeric(df.get("expected_goals", 0), errors="coerce").fillna(0)
    df["expected_assists"] = pd.to_numeric(df.get("expected_assists", 0), errors="coerce").fillna(0)
    df["penalties_order"] = pd.to_numeric(df.get("penalties_order", np.nan), errors="coerce")
    df["position"] = df["element_type"].map(POSITION_MAP)
    df["penalty_taker_flag"] = (df["penalties_order"] == 1).astype(int)

    # per-90 rates (last season minutes in FPL bootstrap)
    df["goals_per90"] = np.where(df["minutes"] > 0, df["goals_scored"] / df["minutes"] * 90, 0.0)
    df["assists_per90"] = np.where(df["minutes"] > 0, df["assists"] / df["minutes"] * 90, 0.0)
    df["xg_per90"] = np.where(df["minutes"] > 0, df["expected_goals"] / df["minutes"] * 90, 0.0)
    df["xa_per90"] = np.where(df["minutes"] > 0, df["expected_assists"] / df["minutes"] * 90, 0.0)

    team_attack = feat.set_index("team")["adj_base_attack"].to_dict()
    team_pts = table.set_index("team")["Pts"].to_dict()
    df["team_attack"] = df["team_name"].map(team_attack).fillna(1.0)
    df["team_pred_pts"] = df["team_name"].map(team_pts).fillna(50)

    inj_names = set()
    if len(injuries) and "player_name" in injuries.columns:
        inj_names = set(injuries["player_name"].dropna().astype(str).str.lower())
    df["injured"] = df["player_name"].astype(str).str.lower().isin(inj_names).astype(int)

    # predicted minutes: blend last season minutes with team attack / role priors
    role_minutes = {"GK": 3200, "DEF": 2800, "MID": 2600, "FWD": 2500}
    base_mins = df["position"].map(role_minutes).fillna(2400)
    hist_mins = df["minutes"].clip(0, 3800)
    pred_minutes = 0.55 * hist_mins + 0.35 * base_mins + 0.10 * (df["team_attack"] * 2700)
    # players with almost no minutes: rookies / new signings — use price/form proxy
    low = hist_mins < 400
    pred_minutes = np.where(
        low,
        0.4 * base_mins + 0.4 * (pd.to_numeric(df["now_cost"], errors="coerce").fillna(50) / 50 * 2200)
        + 0.2 * (df["form"].clip(0, 10) / 10 * 2500),
        pred_minutes,
    )
    pred_minutes = pred_minutes * np.where(df["injured"] == 1, 0.55, 1.0)
    # availability status from FPL
    status = df.get("status", pd.Series(["a"] * len(df))).fillna("a")
    pred_minutes = pred_minutes * np.where(status.isin(["i", "s", "u"]), 0.3, 1.0)
    df["pred_minutes"] = np.clip(pred_minutes, 0, 3600)

    # Feature matrix for RF (train on all players using last-season totals as target proxy)
    feature_cols = [
        "goals_per90",
        "assists_per90",
        "xg_per90",
        "xa_per90",
        "form",
        "team_attack",
        "team_pred_pts",
        "penalty_taker_flag",
        "injured",
        "minutes",
        "now_cost",
    ]
    df["now_cost"] = pd.to_numeric(df["now_cost"], errors="coerce").fillna(50)
    X = df[feature_cols].fillna(0)

    # Goals model
    y_g = df["goals_scored"]
    rf_g = RandomForestRegressor(n_estimators=200, random_state=42, min_samples_leaf=3)
    rf_g.fit(X, y_g)
    # predicted season goals: model rate scaled to minutes + attack uplift
    # Use blend of RF (scaled) and per90 * minutes
    rf_goal_pred = rf_g.predict(X)
    # scale RF (trained on last season) toward this season minutes
    scale = np.where(df["minutes"] > 0, df["pred_minutes"] / df["minutes"].clip(lower=1), 1.0)
    scale = np.clip(scale, 0.4, 1.6)
    goals_from_rf = rf_goal_pred * scale
    goals_from_rate = df["goals_per90"] * (df["pred_minutes"] / 90)
    # xG blend when available
    goals_from_xg = df["xg_per90"] * (df["pred_minutes"] / 90)
    df["pred_goals"] = 0.45 * goals_from_rf + 0.35 * goals_from_rate + 0.20 * goals_from_xg
    df["pred_goals"] *= 0.92 + 0.16 * (df["team_attack"] - 1.0)  # attack uplift
    df["pred_goals"] += 1.8 * df["penalty_taker_flag"]  # pens boost
    df.loc[df["position"] == "GK", "pred_goals"] = 0.0

    # Assists model
    y_a = df["assists"]
    rf_a = RandomForestRegressor(n_estimators=200, random_state=42, min_samples_leaf=3)
    rf_a.fit(X, y_a)
    rf_ast_pred = rf_a.predict(X)
    assists_from_rf = rf_ast_pred * scale
    assists_from_rate = df["assists_per90"] * (df["pred_minutes"] / 90)
    assists_from_xa = df["xa_per90"] * (df["pred_minutes"] / 90)
    df["pred_assists"] = 0.45 * assists_from_rf + 0.35 * assists_from_rate + 0.20 * assists_from_xa
    df["pred_assists"] *= 0.94 + 0.14 * (df["team_attack"] - 1.0)
    df.loc[df["position"] == "GK", "pred_assists"] *= 0.15

    # Filter to plausible contributors (need minutes history or real output)
    pool = df[
        (df["pred_minutes"] >= 900)
        & ((df["minutes"] >= 600) | (df["goals_scored"] + df["assists"] >= 5))
    ].copy()
    # dampen weird RF spikes for near-zero historical scorers
    pool.loc[pool["goals_scored"] <= 1, "pred_goals"] *= 0.35
    pool.loc[pool["assists"] <= 1, "pred_assists"] *= 0.40

    boot = pool.nlargest(25, "pred_goals")[
        ["player_name", "team_name", "position", "pred_minutes", "pred_goals", "goals_scored", "penalty_taker_flag"]
    ].reset_index(drop=True)
    boot.insert(0, "rank", np.arange(1, len(boot) + 1))
    boot["pred_goals"] = boot["pred_goals"].round(1)
    boot["pred_minutes"] = boot["pred_minutes"].round(0).astype(int)

    assist = pool.nlargest(25, "pred_assists")[
        ["player_name", "team_name", "position", "pred_minutes", "pred_assists", "assists"]
    ].reset_index(drop=True)
    assist.insert(0, "rank", np.arange(1, len(assist) + 1))
    assist["pred_assists"] = assist["pred_assists"].round(1)
    assist["pred_minutes"] = assist["pred_minutes"].round(0).astype(int)

    boot.to_csv(OUTPUTS_DIR / "golden_boot_prediction.csv", index=False)
    assist.to_csv(OUTPUTS_DIR / "assist_prediction.csv", index=False)

    print("Golden Boot top 10:")
    print(boot.head(10).to_string(index=False).encode("ascii", "replace").decode("ascii"))
    print("\nAssists top 10:")
    print(assist.head(10).to_string(index=False).encode("ascii", "replace").decode("ascii"))
    return boot, assist


if __name__ == "__main__":
    run_player_models()

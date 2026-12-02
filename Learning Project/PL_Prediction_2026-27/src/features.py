"""Phase 3: feature engineering for all 9 plan metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import (
    CANONICAL_TEAMS,
    HOME_ADVANTAGE,
    PROCESSED_DIR,
    PROMOTED_REGRESSION_TO_MEAN,
    PROMOTED_STRENGTH_SCALE,
    PROMOTED_TEAMS,
    SEASON_WEIGHTS,
    ensure_dirs,
)


def _team_match_rows(hist: pd.DataFrame) -> pd.DataFrame:
    home = hist.rename(
        columns={
            "HomeTeam": "team",
            "AwayTeam": "opponent",
            "FTHG": "gf",
            "FTAG": "ga",
            "HS": "shots_for",
            "AS": "shots_against",
            "HST": "sot_for",
            "AST": "sot_against",
        }
    ).assign(is_home=1)
    away = hist.rename(
        columns={
            "AwayTeam": "team",
            "HomeTeam": "opponent",
            "FTAG": "gf",
            "FTHG": "ga",
            "AS": "shots_for",
            "HS": "shots_against",
            "AST": "sot_for",
            "HST": "sot_against",
        }
    ).assign(is_home=0)
    cols = [
        "Date",
        "season",
        "competition",
        "team",
        "opponent",
        "gf",
        "ga",
        "is_home",
        "shots_for",
        "shots_against",
        "sot_for",
        "sot_against",
    ]
    return pd.concat([home[cols], away[cols]], ignore_index=True)


def _weighted_rates(team_rows: pd.DataFrame, teams: list[str]) -> pd.DataFrame:
    rows = []
    league_home_gf = team_rows.loc[team_rows["is_home"] == 1, "gf"].mean()
    league_away_gf = team_rows.loc[team_rows["is_home"] == 0, "gf"].mean()
    league_home_ga = team_rows.loc[team_rows["is_home"] == 1, "ga"].mean()
    league_away_ga = team_rows.loc[team_rows["is_home"] == 0, "ga"].mean()

    for team in teams:
        sub = team_rows[team_rows["team"] == team]
        if sub.empty:
            rows.append(
                {
                    "team": team,
                    "home_attack": 1.0,
                    "home_defense": 1.0,
                    "away_attack": 1.0,
                    "away_defense": 1.0,
                    "base_attack": 1.0,
                    "base_defense": 1.0,
                    "team_style_score": 0.0,
                    "n_matches_used": 0,
                }
            )
            continue

        w = sub["season"].map(SEASON_WEIGHTS).fillna(0.2)
        # slightly down-weight Championship rows vs PL
        w = w * np.where(sub["competition"].eq("PL"), 1.0, 0.85)

        def _rate(mask, col, league_avg):
            s = sub.loc[mask]
            ww = w.loc[mask]
            if len(s) == 0 or ww.sum() == 0:
                return 1.0
            return float((s[col] * ww).sum() / ww.sum() / max(league_avg, 0.1))

        home_m = sub["is_home"] == 1
        away_m = sub["is_home"] == 0
        ha = _rate(home_m, "gf", league_home_gf)
        hd = _rate(home_m, "ga", league_home_ga)
        aa = _rate(away_m, "gf", league_away_gf)
        ad = _rate(away_m, "ga", league_away_ga)

        style = 0.0
        if "shots_for" in sub.columns and sub["shots_for"].notna().any():
            shots = float((sub["shots_for"].fillna(0) * w).sum() / max(w.sum(), 1e-9))
            style = (shots - 12.0) / 12.0  # ~league avg shots ~12
            style = float(np.clip(style, -0.3, 0.3))

        rows.append(
            {
                "team": team,
                "home_attack": ha,
                "home_defense": hd,
                "away_attack": aa,
                "away_defense": ad,
                "base_attack": (ha + aa) / 2,
                "base_defense": (hd + ad) / 2,
                "team_style_score": style,
                "n_matches_used": int(len(sub)),
            }
        )
    return pd.DataFrame(rows)


def _build_h2h(pl_hist: pd.DataFrame) -> pd.DataFrame:
    """Last-5 meetings PPG for home team vs away team."""
    records = []
    hist = pl_hist.sort_values("Date")
    pairs = hist[["HomeTeam", "AwayTeam"]].drop_duplicates()
    for _, r in pairs.iterrows():
        a, b = r["HomeTeam"], r["AwayTeam"]
        mask = ((hist["HomeTeam"] == a) & (hist["AwayTeam"] == b)) | (
            (hist["HomeTeam"] == b) & (hist["AwayTeam"] == a)
        )
        meets = hist.loc[mask].tail(5)
        if meets.empty:
            continue
        pts = []
        for _, m in meets.iterrows():
            if m["HomeTeam"] == a:
                pts.append(3 if m["FTR"] == "H" else 1 if m["FTR"] == "D" else 0)
            else:
                pts.append(3 if m["FTR"] == "A" else 1 if m["FTR"] == "D" else 0)
        records.append({"home_team": a, "away_team": b, "team_h2h_ppg_last_5": float(np.mean(pts))})
    return pd.DataFrame(records)


def _squad_availability(players: pd.DataFrame, injuries: pd.DataFrame) -> pd.DataFrame:
    # Key players = top 11 by minutes within each team
    players = players.copy()
    players["minutes"] = pd.to_numeric(players["minutes"], errors="coerce").fillna(0)
    key = (
        players.sort_values(["team_name", "minutes"], ascending=[True, False])
        .groupby("team_name", group_keys=False)
        .head(11)
    )
    inj_names = set()
    if injuries is not None and not injuries.empty and "player_name" in injuries.columns:
        inj_names = set(injuries["player_name"].dropna().astype(str).str.lower())

    rows = []
    for team, g in key.groupby("team_name"):
        if inj_names:
            injured = g["player_name"].astype(str).str.lower().isin(inj_names).sum()
        else:
            injured = 0
        avail = 1.0 - (injured / max(len(g), 1)) * 0.5  # soft penalty
        rows.append({"team": team, "squad_availability_index": float(avail), "key_injured_count": int(injured)})
    # ensure all teams
    out = pd.DataFrame(rows)
    missing = [t for t in CANONICAL_TEAMS if t not in set(out["team"])]
    if missing:
        out = pd.concat(
            [out, pd.DataFrame({"team": missing, "squad_availability_index": 1.0, "key_injured_count": 0})],
            ignore_index=True,
        )
    return out


def _preseason_features(preseason: pd.DataFrame) -> pd.DataFrame:
    p = preseason.copy()
    gp = p["preseason_games_played"].fillna(0)
    wins = p["preseason_wins"].fillna(0)
    p["preseason_win_rate"] = np.where(gp > 0, wins / gp, np.nan)
    p["preseason_goal_diff_avg"] = np.where(gp > 0, p["preseason_goal_diff"] / gp, np.nan)
    # signal in [-1, 1]-ish then mapped later
    p["preseason_signal"] = (
        0.6 * (p["preseason_win_rate"].fillna(0.33) - 0.33) / 0.33
        + 0.4 * (p["preseason_goal_diff_avg"].fillna(0) / 2.0)
    ).clip(-1, 1)
    # only trust verified/partial rows with games
    trust = p["preseason_games_played"].fillna(0) > 0
    p.loc[~trust, "preseason_signal"] = 0.0
    return p[["team", "preseason_win_rate", "preseason_goal_diff_avg", "preseason_signal"]]


def _manager_adjustment(managers: pd.DataFrame) -> pd.DataFrame:
    m = managers.copy()
    league_ppg = m["manager_ppg_at_club_last_3_seasons"].mean(skipna=True)
    if pd.isna(league_ppg) or league_ppg == 0:
        league_ppg = 1.4
    # new managers: small uncertain penalty (-2%)
    adj = np.where(
        m["new_manager_flag"] == 1,
        -0.02,
        ((m["manager_ppg_at_club_last_3_seasons"].fillna(league_ppg) - league_ppg) / league_ppg * 0.05).clip(
            -0.05, 0.05
        ),
    )
    m["tactics_adjustment"] = adj
    return m[["team", "manager_tenure_months", "manager_ppg_at_club_last_3_seasons", "new_manager_flag", "tactics_adjustment"]]


def _fixture_load(fixtures: pd.DataFrame, strengths: pd.DataFrame) -> pd.DataFrame:
    """Metric 4/7: congestion months via opponent strength sum."""
    s = strengths.set_index("team")["base_attack"] + (2 - strengths.set_index("team")["base_defense"])
    # higher = stronger opponent
    opp_rating = (s - s.mean()) / max(s.std(), 1e-6)

    rows = []
    for team in CANONICAL_TEAMS:
        home = fixtures[fixtures["home_team"] == team]
        away = fixtures[fixtures["away_team"] == team]
        games = pd.concat(
            [
                home.assign(opponent=home["away_team"], month=home["utcDate"].dt.month),
                away.assign(opponent=away["home_team"], month=away["utcDate"].dt.month),
            ],
            ignore_index=True,
        )
        congest = games[games["month"].isin([11, 12, 3, 4])]
        opp_sum = float(congest["opponent"].map(opp_rating).fillna(0).sum()) if len(congest) else 0.0
        # European/cup proxy: top-half strength teams get +6 estimated extras
        europeanish = float(strengths.loc[strengths["team"] == team, "base_attack"].values[0]) > 1.05
        games_this_season = 38 + (8 if europeanish else 3)
        rows.append(
            {
                "team": team,
                "games_this_season": games_this_season,
                "congested_opponent_strength_sum": opp_sum,
                "fixture_congestion_flag": int(opp_sum > np.percentile([0], 50) or len(congest) >= 10),
            }
        )
    out = pd.DataFrame(rows)
    # set congestion flag by relative opp_sum
    thr = out["congested_opponent_strength_sum"].quantile(0.6)
    out["fixture_congestion_flag"] = (out["congested_opponent_strength_sum"] >= thr).astype(int)
    # tiny fatigue penalty for congested teams
    out["fatigue_penalty"] = np.where(out["fixture_congestion_flag"] == 1, 0.02, 0.0)
    return out


def run_features() -> pd.DataFrame:
    ensure_dirs()
    pl_hist = pd.read_csv(PROCESSED_DIR / "matches_pl_history.csv", parse_dates=["Date"])
    ch_hist = pd.read_csv(PROCESSED_DIR / "matches_championship_history.csv", parse_dates=["Date"])
    fixtures = pd.read_csv(PROCESSED_DIR / "fixtures_2026_27.csv", parse_dates=["utcDate"])
    managers = pd.read_csv(PROCESSED_DIR / "managers.csv")
    preseason = pd.read_csv(PROCESSED_DIR / "preseason.csv")
    players = pd.read_csv(PROCESSED_DIR / "fpl_players.csv")
    injuries = pd.read_csv(PROCESSED_DIR / "injuries.csv")
    teams_meta = pd.read_csv(PROCESSED_DIR / "teams_meta.csv")

    # PL rates for established clubs; Championship for promoted
    pl_rows = _team_match_rows(pl_hist)
    ch_rows = _team_match_rows(ch_hist) if len(ch_hist) else pd.DataFrame()

    established = [t for t in CANONICAL_TEAMS if t not in PROMOTED_TEAMS]
    promoted = list(PROMOTED_TEAMS)

    base_est = _weighted_rates(pl_rows[pl_rows["team"].isin(established)], established)
    if len(ch_rows):
        # use only promoted clubs' Championship rows
        base_prom = _weighted_rates(ch_rows[ch_rows["team"].isin(promoted)], promoted)
        r = PROMOTED_REGRESSION_TO_MEAN
        for col in ["home_attack", "away_attack", "base_attack"]:
            # weaker attack in PL
            scaled = base_prom[col] * PROMOTED_STRENGTH_SCALE
            base_prom[col] = (1 - r) * scaled + r * 0.85
        for col in ["home_defense", "away_defense", "base_defense"]:
            # worse defense in PL (higher conceded rate)
            scaled = base_prom[col] / PROMOTED_STRENGTH_SCALE
            base_prom[col] = (1 - r) * scaled + r * 1.20
    else:
        base_prom = pd.DataFrame(
            {
                "team": promoted,
                "home_attack": 0.85,
                "home_defense": 1.15,
                "away_attack": 0.8,
                "away_defense": 1.2,
                "base_attack": 0.82,
                "base_defense": 1.18,
                "team_style_score": 0.0,
                "n_matches_used": 0,
            }
        )

    strengths = pd.concat([base_est, base_prom], ignore_index=True)

    mgr = _manager_adjustment(managers)
    avail = _squad_availability(players, injuries)
    pre = _preseason_features(preseason)
    load = _fixture_load(fixtures, strengths)
    h2h = _build_h2h(pl_hist)

    feat = strengths.merge(mgr, on="team", how="left")
    feat = feat.merge(avail, on="team", how="left")
    feat = feat.merge(pre, on="team", how="left")
    feat = feat.merge(load, on="team", how="left")
    feat = feat.merge(teams_meta, on="team", how="left")

    feat["squad_availability_index"] = feat["squad_availability_index"].fillna(1.0)
    feat["tactics_adjustment"] = feat["tactics_adjustment"].fillna(-0.02)
    feat["preseason_signal"] = feat["preseason_signal"].fillna(0.0)
    feat["fatigue_penalty"] = feat["fatigue_penalty"].fillna(0.0)

    injury_penalty = (1.0 - feat["squad_availability_index"]).clip(0, 0.15)

    # Formulas from plan section 4b
    for side in ["home_attack", "away_attack", "base_attack"]:
        adj = feat[side] * (1 + feat["tactics_adjustment"])
        adj = adj * (1 - injury_penalty)
        adj = adj * (1 - feat["fatigue_penalty"])
        feat[f"adj_{side}"] = 0.9 * adj + 0.1 * (1 + 0.15 * feat["preseason_signal"]) * feat[side].mean()

    for side in ["home_defense", "away_defense", "base_defense"]:
        # defense: lower is better in our rate (goals conceded / league)
        # injury hits defense less hard (*0.7)
        adj = feat[side] * (1 - feat["tactics_adjustment"] * 0.5)  # good manager -> slightly better defense
        adj = adj * (1 + injury_penalty * 0.7)
        adj = adj * (1 + feat["fatigue_penalty"] * 0.5)
        feat[f"adj_{side}"] = adj

    # normalize adjusted attack/defense so league mean ~1
    for col in [
        "adj_home_attack",
        "adj_away_attack",
        "adj_base_attack",
        "adj_home_defense",
        "adj_away_defense",
        "adj_base_defense",
    ]:
        feat[col] = feat[col] / feat[col].mean()

    feat["home_advantage"] = HOME_ADVANTAGE
    feat.to_csv(PROCESSED_DIR / "team_features.csv", index=False)
    h2h.to_csv(PROCESSED_DIR / "h2h_features.csv", index=False)

    print("Top 5 attack:")
    print(feat.nsmallest(5, "adj_base_defense")[["team", "adj_base_attack", "adj_base_defense"]].to_string(index=False))
    print("\nTop 5 by adj_base_attack:")
    print(feat.nlargest(5, "adj_base_attack")[["team", "adj_base_attack", "adj_base_defense"]].to_string(index=False))
    print("\nBottom 5 attack:")
    print(feat.nsmallest(5, "adj_base_attack")[["team", "adj_base_attack", "adj_base_defense"]].to_string(index=False))
    return feat


if __name__ == "__main__":
    run_features()

"""Phase 2: clean and align all raw sources."""
from __future__ import annotations

import pandas as pd

from src.utils import (
    CANONICAL_TEAMS,
    PROCESSED_DIR,
    PROMOTED_TEAMS,
    RAW_DIR,
    canonicalize,
    ensure_dirs,
)


def _load_pl_history() -> pd.DataFrame:
    frames = []
    for season in ("2023-24", "2024-25", "2025-26"):
        df = pd.read_csv(RAW_DIR / f"pl_matches_{season}.csv")
        df["season"] = season
        df["competition"] = "PL"
        frames.append(df)
    hist = pd.concat(frames, ignore_index=True)
    hist["HomeTeam"] = hist["HomeTeam"].map(canonicalize)
    hist["AwayTeam"] = hist["AwayTeam"].map(canonicalize)
    hist["Date"] = pd.to_datetime(hist["Date"], dayfirst=True, errors="coerce")
    keep = [
        "Date",
        "season",
        "competition",
        "HomeTeam",
        "AwayTeam",
        "FTHG",
        "FTAG",
        "FTR",
        "HS",
        "AS",
        "HST",
        "AST",
    ]
    return hist[[c for c in keep if c in hist.columns]].dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"])


def _load_championship_history() -> pd.DataFrame:
    frames = []
    for season in ("2023-24", "2024-25", "2025-26"):
        path = RAW_DIR / f"championship_matches_{season}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df["season"] = season
        df["competition"] = "CH"
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    hist = pd.concat(frames, ignore_index=True)
    hist["HomeTeam"] = hist["HomeTeam"].map(canonicalize)
    hist["AwayTeam"] = hist["AwayTeam"].map(canonicalize)
    hist["Date"] = pd.to_datetime(hist["Date"], dayfirst=True, errors="coerce")
    keep = [
        "Date",
        "season",
        "competition",
        "HomeTeam",
        "AwayTeam",
        "FTHG",
        "FTAG",
        "FTR",
        "HS",
        "AS",
        "HST",
        "AST",
    ]
    return hist[[c for c in keep if c in hist.columns]].dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"])


def _load_fixtures() -> pd.DataFrame:
    fx = pd.read_csv(RAW_DIR / "pl_2026_27_fixtures.csv")
    out = pd.DataFrame(
        {
            "match_id": fx["id"],
            "utcDate": pd.to_datetime(fx["utcDate"], utc=True),
            "matchday": fx["matchday"],
            "status": fx["status"],
            "home_team": fx["homeTeam.name"].map(canonicalize),
            "away_team": fx["awayTeam.name"].map(canonicalize),
        }
    )
    return out.sort_values(["matchday", "utcDate"]).reset_index(drop=True)


def _load_managers() -> pd.DataFrame:
    m = pd.read_csv(RAW_DIR / "manager_info_filled.csv")
    m["team"] = m["team"].map(canonicalize)
    m = m[m["team"].isin(CANONICAL_TEAMS)].copy()
    m["tenure_start_date"] = pd.to_datetime(m["tenure_start_date"], errors="coerce")
    ref = pd.Timestamp("2026-08-21")
    m["manager_tenure_months"] = ((ref - m["tenure_start_date"]).dt.days / 30.44).clip(lower=0)
    m["manager_ppg_at_club_last_3_seasons"] = pd.to_numeric(
        m["manager_ppg_at_club_last_3_seasons"], errors="coerce"
    )
    m["new_manager_flag"] = pd.to_numeric(m["new_manager_flag"], errors="coerce").fillna(0).astype(int)
    return m


def _load_preseason() -> pd.DataFrame:
    p = pd.read_csv(RAW_DIR / "preseason_form_filled.csv")
    p["team"] = p["team"].map(canonicalize)
    p = p[p["team"].isin(CANONICAL_TEAMS)].copy()
    for col in [
        "preseason_games_played",
        "preseason_wins",
        "preseason_draws",
        "preseason_losses",
        "preseason_goal_diff",
    ]:
        p[col] = pd.to_numeric(p[col], errors="coerce")
    # Liverpool partial note: fill known approx W3 D1 L2 GD~+1 from note text if blank
    return p


def _load_fpl() -> tuple[pd.DataFrame, pd.DataFrame]:
    teams = pd.read_csv(RAW_DIR / "fpl_teams.csv")
    players = pd.read_csv(RAW_DIR / "fpl_players.csv")
    teams["team_name"] = teams["name"].map(canonicalize)
    # FPL id -> canonical
    id_map = dict(zip(teams["id"], teams["team_name"]))
    players["team_name"] = players["team"].map(id_map)
    players = players[players["team_name"].isin(CANONICAL_TEAMS)].copy()
    players["player_name"] = (
        players["first_name"].fillna("").astype(str) + " " + players["second_name"].fillna("").astype(str)
    ).str.strip()
    return teams, players


def _load_injuries() -> pd.DataFrame:
    path = RAW_DIR / "current_injuries.csv"
    if not path.exists() or path.stat().st_size < 10:
        return pd.DataFrame(columns=["team_name", "player_name", "reason"])
    inj = pd.read_csv(path)
    if inj.empty:
        return pd.DataFrame(columns=["team_name", "player_name", "reason"])
    # API-Football flatten columns vary; handle common patterns
    team_col = next((c for c in inj.columns if "team" in c.lower() and "name" in c.lower()), None)
    player_col = next((c for c in inj.columns if "player" in c.lower() and "name" in c.lower()), None)
    reason_col = next((c for c in inj.columns if "reason" in c.lower()), None)
    out = pd.DataFrame(
        {
            "team_name": inj[team_col].map(canonicalize) if team_col else None,
            "player_name": inj[player_col] if player_col else None,
            "reason": inj[reason_col] if reason_col else None,
        }
    )
    return out.dropna(subset=["team_name"])


def run_clean() -> dict[str, pd.DataFrame]:
    ensure_dirs()
    pl_hist = _load_pl_history()
    ch_hist = _load_championship_history()
    fixtures = _load_fixtures()
    managers = _load_managers()
    preseason = _load_preseason()
    fpl_teams, fpl_players = _load_fpl()
    injuries = _load_injuries()

    # Sanity: fixtures must be exactly the 20 canonical clubs
    fx_teams = set(fixtures["home_team"]) | set(fixtures["away_team"])
    assert fx_teams == set(CANONICAL_TEAMS), f"Fixture teams mismatch: {fx_teams ^ set(CANONICAL_TEAMS)}"

    teams_meta = pd.DataFrame({"team": CANONICAL_TEAMS})
    teams_meta["promoted"] = teams_meta["team"].isin(PROMOTED_TEAMS).astype(int)

    pl_hist.to_csv(PROCESSED_DIR / "matches_pl_history.csv", index=False)
    ch_hist.to_csv(PROCESSED_DIR / "matches_championship_history.csv", index=False)
    fixtures.to_csv(PROCESSED_DIR / "fixtures_2026_27.csv", index=False)
    managers.to_csv(PROCESSED_DIR / "managers.csv", index=False)
    preseason.to_csv(PROCESSED_DIR / "preseason.csv", index=False)
    fpl_players.to_csv(PROCESSED_DIR / "fpl_players.csv", index=False)
    fpl_teams.to_csv(PROCESSED_DIR / "fpl_teams.csv", index=False)
    injuries.to_csv(PROCESSED_DIR / "injuries.csv", index=False)
    teams_meta.to_csv(PROCESSED_DIR / "teams_meta.csv", index=False)

    return {
        "pl_hist": pl_hist,
        "ch_hist": ch_hist,
        "fixtures": fixtures,
        "managers": managers,
        "preseason": preseason,
        "fpl_players": fpl_players,
        "fpl_teams": fpl_teams,
        "injuries": injuries,
        "teams_meta": teams_meta,
    }


if __name__ == "__main__":
    out = run_clean()
    for k, v in out.items():
        print(f"{k}: {len(v)} rows")

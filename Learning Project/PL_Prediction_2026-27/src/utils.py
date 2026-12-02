"""Shared constants and team-name mapping for PL 2026-27 prediction."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CHARTS_DIR = OUTPUTS_DIR / "charts"

SEASON_WEIGHTS = {"2023-24": 0.2, "2024-25": 0.3, "2025-26": 0.5}
PROMOTED_TEAMS = {"Coventry City", "Hull City", "Ipswich Town"}
# Historical average: promoted sides underperform Championship form in PL
PROMOTED_STRENGTH_SCALE = 0.62
# Pull promoted ratings toward league-average after Championship scaling
PROMOTED_REGRESSION_TO_MEAN = 0.40
HOME_ADVANTAGE = 0.28  # additive log-space approx via multiplicative on xG
N_SIMS = 5000
RNG_SEED = 42

# Canonical 20 clubs for 2026-27 (short display names used everywhere after cleaning)
CANONICAL_TEAMS = [
    "Arsenal",
    "Aston Villa",
    "Bournemouth",
    "Brentford",
    "Brighton",
    "Chelsea",
    "Coventry City",
    "Crystal Palace",
    "Everton",
    "Fulham",
    "Hull City",
    "Ipswich Town",
    "Leeds United",
    "Liverpool",
    "Manchester City",
    "Manchester United",
    "Newcastle United",
    "Nottingham Forest",
    "Sunderland",
    "Tottenham Hotspur",
]

# Map every known alias -> canonical name
TEAM_NAME_MAP: dict[str, str] = {
    # football-data.co.uk
    "Arsenal": "Arsenal",
    "Aston Villa": "Aston Villa",
    "Bournemouth": "Bournemouth",
    "Brentford": "Brentford",
    "Brighton": "Brighton",
    "Burnley": "Burnley",
    "Chelsea": "Chelsea",
    "Crystal Palace": "Crystal Palace",
    "Everton": "Everton",
    "Fulham": "Fulham",
    "Leeds": "Leeds United",
    "Liverpool": "Liverpool",
    "Man City": "Manchester City",
    "Man United": "Manchester United",
    "Newcastle": "Newcastle United",
    "Nott'm Forest": "Nottingham Forest",
    "Sunderland": "Sunderland",
    "Tottenham": "Tottenham Hotspur",
    "West Ham": "West Ham United",
    "Wolves": "Wolverhampton Wanderers",
    "Ipswich": "Ipswich Town",
    "Luton": "Luton Town",
    "Sheffield United": "Sheffield United",
    "Coventry": "Coventry City",
    "Hull": "Hull City",
    # football-data.org full / short
    "Arsenal FC": "Arsenal",
    "Aston Villa FC": "Aston Villa",
    "AFC Bournemouth": "Bournemouth",
    "Brentford FC": "Brentford",
    "Brighton & Hove Albion FC": "Brighton",
    "Brighton Hove": "Brighton",
    "Chelsea FC": "Chelsea",
    "Coventry City FC": "Coventry City",
    "Coventry City": "Coventry City",
    "Crystal Palace FC": "Crystal Palace",
    "Everton FC": "Everton",
    "Fulham FC": "Fulham",
    "Hull City AFC": "Hull City",
    "Hull City": "Hull City",
    "Ipswich Town FC": "Ipswich Town",
    "Ipswich Town": "Ipswich Town",
    "Leeds United FC": "Leeds United",
    "Leeds United": "Leeds United",
    "Liverpool FC": "Liverpool",
    "Manchester City FC": "Manchester City",
    "Manchester United FC": "Manchester United",
    "Newcastle United FC": "Newcastle United",
    "Newcastle United": "Newcastle United",
    "Nottingham Forest FC": "Nottingham Forest",
    "Nottingham Forest": "Nottingham Forest",
    "Nottingham": "Nottingham Forest",
    "Sunderland AFC": "Sunderland",
    "Tottenham Hotspur FC": "Tottenham Hotspur",
    "Tottenham Hotspur": "Tottenham Hotspur",
    "Man City": "Manchester City",
    "Man United": "Manchester United",
    # FPL
    "Man Utd": "Manchester United",
    "Nott'm Forest": "Nottingham Forest",
    "Spurs": "Tottenham Hotspur",
    "Leeds": "Leeds United",
    # manager / preseason sheets
    "Manchester City": "Manchester City",
    "Manchester United": "Manchester United",
}


def canonicalize(name: str) -> str:
    if name is None or (isinstance(name, float) and str(name) == "nan"):
        return name
    name = str(name).strip()
    if name in TEAM_NAME_MAP:
        return TEAM_NAME_MAP[name]
    # soft fallbacks
    for alias, canon in TEAM_NAME_MAP.items():
        if alias.lower() == name.lower():
            return canon
    return name


def ensure_dirs() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

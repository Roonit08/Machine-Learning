"""Phase 4: Dixon-Coles / Poisson + Monte Carlo season simulation."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import poisson

from src.utils import N_SIMS, OUTPUTS_DIR, PROCESSED_DIR, RNG_SEED, ensure_dirs

RHO = -0.13
MAX_GOALS = 8
LEAGUE_AVG_HOME = 1.55
LEAGUE_AVG_AWAY = 1.20


def dixon_coles_tau(x: int, y: int, lam: float, mu: float, rho: float = RHO) -> float:
    if x == 0 and y == 0:
        return 1 - lam * mu * rho
    if x == 0 and y == 1:
        return 1 + lam * rho
    if x == 1 and y == 0:
        return 1 + mu * rho
    if x == 1 and y == 1:
        return 1 - rho
    return 1.0


def score_matrix(lam: float, mu: float, rho: float = RHO, max_goals: int = MAX_GOALS) -> np.ndarray:
    xs = np.arange(0, max_goals + 1)
    ys = np.arange(0, max_goals + 1)
    px = poisson.pmf(xs, lam)
    py = poisson.pmf(ys, mu)
    mat = np.outer(px, py)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            mat[i, j] *= dixon_coles_tau(int(x), int(y), lam, mu, rho)
    mat = np.clip(mat, 0, None)
    s = mat.sum()
    if s <= 0:
        mat = np.outer(px, py)
        s = mat.sum()
    return mat / s


def expected_goals(
    home: str,
    away: str,
    feat: pd.DataFrame,
    h2h: pd.DataFrame | None = None,
) -> tuple[float, float]:
    f = feat.set_index("team")
    lam = LEAGUE_AVG_HOME * f.loc[home, "adj_home_attack"] * f.loc[away, "adj_away_defense"]
    mu = LEAGUE_AVG_AWAY * f.loc[away, "adj_away_attack"] * f.loc[home, "adj_home_defense"]
    style_h = float(f.loc[home, "team_style_score"])
    style_a = float(f.loc[away, "team_style_score"])
    lam *= 1 + 0.03 * style_h
    mu *= 1 + 0.03 * style_a

    if h2h is not None and len(h2h):
        row = h2h[(h2h["home_team"] == home) & (h2h["away_team"] == away)]
        if len(row):
            ppg = float(row["team_h2h_ppg_last_5"].iloc[0])
            nudge = np.clip((ppg - 1.4) / 1.4 * 0.04, -0.04, 0.04)
            lam *= 1 + nudge
            mu *= 1 - nudge * 0.5
    return float(np.clip(lam, 0.2, 4.5)), float(np.clip(mu, 0.15, 4.0))


def simulate_season(
    fixtures: pd.DataFrame,
    feat: pd.DataFrame,
    h2h: pd.DataFrame,
    n_sims: int = N_SIMS,
    seed: int = RNG_SEED,
):
    rng = np.random.default_rng(seed)
    teams = sorted(feat["team"].unique())
    team_index = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)

    fixtures = fixtures.reset_index(drop=True)
    flat_cdfs = []
    for _, row in fixtures.iterrows():
        lam, mu = expected_goals(row["home_team"], row["away_team"], feat, h2h)
        flat_cdfs.append(np.cumsum(score_matrix(lam, mu).ravel()))

    points = np.zeros((n_sims, n_teams), dtype=np.int16)
    gf = np.zeros((n_sims, n_teams), dtype=np.int16)
    ga = np.zeros((n_sims, n_teams), dtype=np.int16)
    wins = np.zeros((n_sims, n_teams), dtype=np.int16)
    draws = np.zeros((n_sims, n_teams), dtype=np.int16)
    losses = np.zeros((n_sims, n_teams), dtype=np.int16)

    max_g = MAX_GOALS
    n_scores = (max_g + 1) ** 2

    for fi, (_, row) in enumerate(fixtures.iterrows()):
        hi = team_index[row["home_team"]]
        ai = team_index[row["away_team"]]
        cdf = flat_cdfs[fi]
        u = rng.random(n_sims)
        idx = np.clip(np.searchsorted(cdf, u, side="right"), 0, n_scores - 1)
        hg = idx // (max_g + 1)
        ag = idx % (max_g + 1)

        gf[:, hi] += hg
        ga[:, hi] += ag
        gf[:, ai] += ag
        ga[:, ai] += hg

        home_win = hg > ag
        away_win = ag > hg
        draw = hg == ag

        points[:, hi] += home_win * 3 + draw
        points[:, ai] += away_win * 3 + draw
        wins[:, hi] += home_win
        wins[:, ai] += away_win
        draws[:, hi] += draw
        draws[:, ai] += draw
        losses[:, hi] += away_win
        losses[:, ai] += home_win

    gd = gf - ga
    ranks = np.zeros((n_sims, n_teams), dtype=np.int16)
    for s in range(n_sims):
        order = np.lexsort((-gf[s], -gd[s], -points[s]))
        pos = np.empty(n_teams, dtype=np.int16)
        pos[order] = np.arange(1, n_teams + 1)
        ranks[s] = pos

    table = pd.DataFrame(
        {
            "team": teams,
            "P": 38,
            "W": wins.mean(axis=0).round(1),
            "D": draws.mean(axis=0).round(1),
            "L": losses.mean(axis=0).round(1),
            "GF": gf.mean(axis=0).round(1),
            "GA": ga.mean(axis=0).round(1),
            "GD": gd.mean(axis=0).round(1),
            "Pts": points.mean(axis=0).round(1),
            "avg_position": ranks.mean(axis=0).round(2),
            "title_prob": (ranks == 1).mean(axis=0),
            "top4_prob": (ranks <= 4).mean(axis=0),
            "relegation_prob": (ranks >= 18).mean(axis=0),
        }
    )
    table = table.sort_values(["Pts", "GD", "GF"], ascending=False).reset_index(drop=True)
    table.insert(0, "Pos", np.arange(1, len(table) + 1))

    pred = table.copy()
    for c in ["W", "D", "L", "GF", "GA", "GD", "Pts"]:
        pred[c] = pred[c].round().astype(int)
    pred["L"] = 38 - pred["W"] - pred["D"]
    pred["GD"] = pred["GF"] - pred["GA"]
    pred = pred.sort_values(["Pts", "GD", "GF"], ascending=False).reset_index(drop=True)
    pred["Pos"] = np.arange(1, len(pred) + 1)

    extras = {
        "teams": teams,
        "title_prob": dict(zip(teams, (ranks == 1).mean(axis=0))),
        "relegation_prob": dict(zip(teams, (ranks >= 18).mean(axis=0))),
        "top4_prob": dict(zip(teams, (ranks <= 4).mean(axis=0))),
    }
    return pred, table, extras


def _points_progression(
    fixtures: pd.DataFrame, feat: pd.DataFrame, h2h: pd.DataFrame, n_sims: int = 800
) -> pd.DataFrame:
    rng = np.random.default_rng(RNG_SEED + 7)
    teams = sorted(feat["team"].unique())
    team_index = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)
    pts = np.zeros((n_sims, n_teams), dtype=np.float32)
    history = np.zeros((38, n_teams), dtype=np.float32)

    fx = fixtures.sort_values(["matchday", "utcDate"]).reset_index(drop=True)
    precomputed = []
    for _, row in fx.iterrows():
        lam, mu = expected_goals(row["home_team"], row["away_team"], feat, h2h)
        precomputed.append(
            (
                team_index[row["home_team"]],
                team_index[row["away_team"]],
                int(row["matchday"]),
                np.cumsum(score_matrix(lam, mu).ravel()),
            )
        )

    last_md = 0
    for hi, ai, md, cdf in precomputed:
        if md != last_md and last_md > 0:
            history[last_md - 1] = pts.mean(axis=0)
        last_md = md
        u = rng.random(n_sims)
        idx = np.clip(np.searchsorted(cdf, u, side="right"), 0, len(cdf) - 1)
        hg = idx // (MAX_GOALS + 1)
        ag = idx % (MAX_GOALS + 1)
        home_win = hg > ag
        away_win = ag > hg
        draw = hg == ag
        pts[:, hi] += home_win * 3 + draw
        pts[:, ai] += away_win * 3 + draw
    history[37] = pts.mean(axis=0)
    for i in range(1, 38):
        if history[i].sum() == 0:
            history[i] = history[i - 1]

    prog = pd.DataFrame(history, columns=teams)
    prog.insert(0, "matchday", np.arange(1, 39))
    return prog


def _monthly_wdl(fixtures: pd.DataFrame, feat: pd.DataFrame, h2h: pd.DataFrame) -> pd.DataFrame:
    records = []
    fx = fixtures.copy()
    fx["month"] = fx["utcDate"].dt.month
    idx = np.arange(MAX_GOALS + 1)
    home_win_mask = idx[:, None] > idx[None, :]
    draw_mask = idx[:, None] == idx[None, :]
    away_win_mask = idx[:, None] < idx[None, :]

    for team in sorted(feat["team"].unique()):
        for month in [8, 9, 10, 11, 12, 1, 2, 3, 4, 5]:
            sub = fx[((fx["home_team"] == team) | (fx["away_team"] == team)) & (fx["month"] == month)]
            if sub.empty:
                continue
            w = d = l = 0.0
            for _, row in sub.iterrows():
                lam, mu = expected_goals(row["home_team"], row["away_team"], feat, h2h)
                mat = score_matrix(lam, mu)
                p_home_win = float(mat[home_win_mask].sum())
                p_draw = float(mat[draw_mask].sum())
                p_away_win = float(mat[away_win_mask].sum())
                if row["home_team"] == team:
                    w += p_home_win
                    d += p_draw
                    l += p_away_win
                else:
                    w += p_away_win
                    d += p_draw
                    l += p_home_win
            records.append({"team": team, "month": month, "W": w, "D": d, "L": l})
    return pd.DataFrame(records)


def run_table_model(n_sims: int = N_SIMS) -> pd.DataFrame:
    ensure_dirs()
    feat = pd.read_csv(PROCESSED_DIR / "team_features.csv")
    fixtures = pd.read_csv(PROCESSED_DIR / "fixtures_2026_27.csv", parse_dates=["utcDate"])
    h2h = pd.read_csv(PROCESSED_DIR / "h2h_features.csv")

    pred, detailed, extras = simulate_season(fixtures, feat, h2h, n_sims=n_sims)
    pred.to_csv(OUTPUTS_DIR / "predicted_table.csv", index=False)
    detailed.to_csv(OUTPUTS_DIR / "predicted_table_detailed.csv", index=False)

    prog = _points_progression(fixtures, feat, h2h)
    prog.to_csv(OUTPUTS_DIR / "points_progression.csv", index=False)

    monthly = _monthly_wdl(fixtures, feat, h2h)
    monthly.to_csv(OUTPUTS_DIR / "monthly_wdl.csv", index=False)

    probs = pd.DataFrame(
        {
            "team": extras["teams"],
            "title_prob": [extras["title_prob"][t] for t in extras["teams"]],
            "top4_prob": [extras["top4_prob"][t] for t in extras["teams"]],
            "relegation_prob": [extras["relegation_prob"][t] for t in extras["teams"]],
        }
    )
    probs.to_csv(OUTPUTS_DIR / "outcome_probabilities.csv", index=False)
    (OUTPUTS_DIR / "sim_meta.json").write_text(json.dumps({"n_sims": n_sims, "rho": RHO, "seed": RNG_SEED}, indent=2))

    print(pred.to_string(index=False))
    return pred


if __name__ == "__main__":
    run_table_model()

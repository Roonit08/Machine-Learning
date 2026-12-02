"""Streamlit app — reads outputs only (no modeling)."""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
CHARTS = OUTPUTS / "charts"

st.set_page_config(page_title="PL 2026-27 Predictions", layout="wide")
st.title("Premier League 2026-27 Season Predictions")
st.caption("Dixon-Coles Poisson + Monte Carlo · FPL player models · no neural nets")

page = st.sidebar.radio("Navigate", ["Predicted Table", "Golden Boot & Assists", "Charts & Insights"])


@st.cache_data
def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(OUTPUTS / name)


if page == "Predicted Table":
    table = load_csv("predicted_table.csv")
    detailed = load_csv("predicted_table_detailed.csv")
    probs = load_csv("outcome_probabilities.csv")

    st.subheader("Predicted final table")
    show = table[["Pos", "team", "P", "W", "D", "L", "GF", "GA", "GD", "Pts"]]
    st.dataframe(show, use_container_width=True, hide_index=True)

    c1, c2, c3 = st.columns(3)
    top = detailed.iloc[0]
    with c1:
        st.metric("Title favourite", top["team"], f"{top['title_prob']:.0%} title prob")
    with c2:
        t4 = detailed.nlargest(4, "top4_prob")["team"].tolist()
        st.metric("Top-4 core", ", ".join(t4[:2]))
    with c3:
        rel = probs.nlargest(1, "relegation_prob").iloc[0]
        st.metric("Most likely relegated", rel["team"], f"{rel['relegation_prob']:.0%}")

    st.subheader("Outcome probabilities")
    probs_view = probs.sort_values("title_prob", ascending=False).copy()
    for col in ["title_prob", "top4_prob", "relegation_prob"]:
        probs_view[col] = (probs_view[col] * 100).round(1).astype(str) + "%"
    st.dataframe(probs_view, use_container_width=True, hide_index=True)

elif page == "Golden Boot & Assists":
    boot = load_csv("golden_boot_prediction.csv")
    assist = load_csv("assist_prediction.csv")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Golden Boot")
        st.dataframe(boot.head(15), use_container_width=True, hide_index=True)
        st.success(f"Predicted winner: **{boot.iloc[0]['player_name']}** ({boot.iloc[0]['pred_goals']} goals)")
    with c2:
        st.subheader("Top Assists")
        st.dataframe(assist.head(15), use_container_width=True, hide_index=True)
        st.success(f"Predicted leader: **{assist.iloc[0]['player_name']}** ({assist.iloc[0]['pred_assists']} assists)")

else:
    st.subheader("Charts")
    charts = [
        ("predicted_points.png", "Predicted points"),
        ("title_race.png", "Title race"),
        ("relegation_race.png", "Relegation race"),
        ("points_progression.png", "Points progression"),
        ("attack_vs_defense.png", "Attack vs Defense"),
        ("golden_boot.png", "Golden Boot race"),
        ("assist_race.png", "Assist race"),
        ("monthly_wdl_favourite.png", "Monthly W/D/L (favourite)"),
    ]
    for fname, title in charts:
        path = CHARTS / fname
        if path.exists():
            st.markdown(f"**{title}**")
            st.image(str(path), use_container_width=True)
        else:
            st.warning(f"Missing chart: {fname}")

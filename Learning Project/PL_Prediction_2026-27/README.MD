# Premier League 2026-27 Season Prediction

One-day ML project: predict the full 20-team table, Golden Boot, and top assists using **Dixon-Coles Poisson + Monte Carlo** (no neural nets).

## Results snapshot (5,000 season sims)

| Pos | Team | Pts | Title prob |
|-----|------|-----|------------|
| 1 | Arsenal | 81 | ~66% |
| 2 | Manchester City | 76 | ~28% |
| 3 | Liverpool | 67 | ~5% |
| 4 | Chelsea | 58 | — |

- **Golden Boot favourite:** Erling Haaland  
- **Assist leader favourite:** Bruno Fernandes  

Full CSVs live in `outputs/`. Charts in `outputs/charts/`.

## Quick start

```bash
# from project root, with venv active
pip install -r requirements.txt

# re-run Phase 2 → 6
python -m src.run_all

# Streamlit app
streamlit run app/streamlit_app.py
```

API keys (already used in Phase 1) go in `.env`:

```
FOOTBALL_DATA_API_KEY=...
API_FOOTBALL_KEY=...
```

## Project layout

```
data/raw/            # Phase 1 downloads + manual manager/preseason sheets
data/processed/      # cleaned tables
notebooks/           # 01 fetch → 06 visualization
src/                 # shared utils + runnable phase modules
outputs/             # predicted_table, golden_boot, assists, charts
app/streamlit_app.py # display-only dashboard
```

## Method (short)

1. **Strengths** from last 3 PL seasons (weights 0.2 / 0.3 / 0.5), home/away split.  
2. **Promoted clubs** (Coventry, Hull, Ipswich) use Championship form × PL penalty.  
3. Bounded adjustments for manager PPG, injuries, preseason, congestion (≤ ~10–15% combined).  
4. Each fixture → Dixon-Coles scoreline grid → **5,000** full-season Monte Carlo sims.  
5. Players: RF + per-90 rates × predicted minutes, boosted by team attack / pens.

See `PL_Table_Prediction_Plan.txt` for the full phase checklist.

## Notebooks

| Notebook | Phase |
|----------|-------|
| `1_fetch_data.ipynb` | 1 — data collection |
| `02_clean_data.ipynb` | 2 — cleaning |
| `03_feature_engineering.ipynb` | 3 — features |
| `04_table_model.ipynb` | 4 — table sims |
| `05_player_models.ipynb` | 5 — GB / assists |
| `06_analysis_visualization.ipynb` | 6 — charts |

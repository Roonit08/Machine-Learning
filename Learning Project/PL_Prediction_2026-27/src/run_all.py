"""Run Phases 2-6 end-to-end."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clean import run_clean
from src.features import run_features
from src.player_models import run_player_models
from src.table_model import run_table_model
from src.visualize import run_visualization


def main() -> None:
    print("=== Phase 2: Cleaning ===")
    run_clean()
    print("=== Phase 3: Features ===")
    run_features()
    print("=== Phase 4: Table model ===")
    run_table_model(n_sims=5000)
    print("=== Phase 5: Player models ===")
    run_player_models()
    print("=== Phase 6: Visualization ===")
    run_visualization()
    print("=== DONE ===")


if __name__ == "__main__":
    main()

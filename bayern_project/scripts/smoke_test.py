from pathlib import Path
import py_compile

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    py_compile.compile(str(ROOT / "app.py"), doraise=True)
    matches = pd.read_csv(ROOT / "data" / "01_bayern_matches_1990_2026.csv")
    seasons = pd.read_csv(ROOT / "data" / "02_bayern_season_summary.csv")
    players = pd.read_csv(ROOT / "data" / "04_bayern_player_seasons_2014_2026.csv")
    shots = pd.read_csv(ROOT / "data" / "06_bayern_shot_events_2014_2022.csv")
    availability = pd.read_csv(ROOT / "data" / "07_data_availability_by_season.csv")
    player_history = pd.read_csv(ROOT / "data" / "11_bayern_player_season_history_1990_2026.csv")
    player_archive = pd.read_csv(ROOT / "data" / "12_bayern_player_archive_1990_2026.csv")

    assert len(matches) == 1_228
    assert matches["match_id"].is_unique
    assert matches["season_start"].min() == 1990 and matches["season_start"].max() == 2025
    assert len(seasons) == 36 and seasons["champion"].sum() == 23
    assert players["season_start"].min() == 2014 and players["season_start"].max() == 2025
    assert len(shots) == 6_717
    assert availability["match_results"].all()
    assert availability["player_archive"].all()
    assert len(player_history) == 950 and player_history["season"].nunique() == 36
    assert len(player_archive) == 282 and player_archive["player_id"].is_unique
    assert player_history["appearances"].gt(0).all()
    assert player_archive["player"].eq("Thomas Müller").any()
    assert player_archive["player_image_url"].notna().sum() >= 190
    assert (ROOT / "assets" / "fc_bayern_logo.svg").stat().st_size > 1_000
    assert (ROOT / "assets" / "bayern_stadium_dark.webp").stat().st_size > 50_000
    assert (ROOT / "outputs" / "BAYERN_UNIFIED_DATA_1990_2026.xlsx").stat().st_size > 100_000
    print("Smoke test passed: matches, all-player archive, workbook, branding and app are ready.")


if __name__ == "__main__":
    main()

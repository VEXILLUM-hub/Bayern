"""Build the FC Bayern 1990-present analytical data mart.

The script deliberately keeps unavailable statistics as null.  It never fills
historical xG, passing or shot data with estimates.
"""

from __future__ import annotations

from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
SOURCES = WORKSPACE / "sources"
OUT = ROOT / "data"


def season_label(year: int) -> str:
    return f"{year}/{str(year + 1)[-2:]}"


def norm_text(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def canonical_team(value: object) -> str:
    text = str(value).strip()
    if "bayern" in text.lower():
        return "Bayern München"
    aliases = {
        "Dortmund": "Borussia Dortmund",
        "M'gladbach": "Borussia Mönchengladbach",
        "Munich 1860": "1860 München",
        "Leverkusen": "Bayer Leverkusen",
        "Schalke 04": "FC Schalke 04",
        "FC Koln": "1. FC Köln",
        "Koln": "1. FC Köln",
        "Nurnberg": "1. FC Nürnberg",
        "Hamburg": "Hamburger SV",
        "Hertha": "Hertha BSC",
        "Ein Frankfurt": "Eintracht Frankfurt",
        "Hannover": "Hannover 96",
        "Mainz": "1. FSV Mainz 05",
        "Wolfsburg": "VfL Wolfsburg",
        "Stuttgart": "VfB Stuttgart",
        "Freiburg": "SC Freiburg",
        "Bochum": "VfL Bochum",
    }
    return aliases.get(text, text)


def load_league_matches() -> pd.DataFrame:
    historical_path = SOURCES / "all_games" / "AllBundesligaGamesEver.csv"
    historical = pd.read_csv(historical_path, sep=";")
    historical = historical[
        historical["League"].eq("1. Bundesliga")
        & historical["SeasonFrom"].between(1990, 1992)
        & ~historical["Aborted"].fillna(False)
        & ~historical["Annulled"].fillna(False)
    ].copy()
    old = pd.DataFrame(
        {
            "season_start": historical["SeasonFrom"].astype(int),
            "match_date": pd.to_datetime(historical["Date"], errors="coerce"),
            "matchday": pd.to_numeric(historical["Matchday"], errors="coerce"),
            "home_team": historical["Home"].map(canonical_team),
            "away_team": historical["Guest"].map(canonical_team),
            "home_goals": pd.to_numeric(historical["Score90Home"], errors="coerce"),
            "away_goals": pd.to_numeric(historical["Score90Guest"], errors="coerce"),
            "ht_home_goals": pd.to_numeric(historical["Score45Home"], errors="coerce"),
            "ht_away_goals": pd.to_numeric(historical["Score45Guest"], errors="coerce"),
            "referee": pd.NA,
            "home_shots": np.nan,
            "away_shots": np.nan,
            "home_shots_on_target": np.nan,
            "away_shots_on_target": np.nan,
            "home_fouls": np.nan,
            "away_fouls": np.nan,
            "home_corners": np.nan,
            "away_corners": np.nan,
            "home_yellow": np.nan,
            "away_yellow": np.nan,
            "home_red": np.nan,
            "away_red": np.nan,
            "result_source": "AllBundesligaGamesEver/Kicker",
        }
    )

    frames = [old]
    for path in sorted((SOURCES / "football_data" / "datasets" / "bundesliga").glob("season-*.csv")):
        code = path.stem.split("-")[-1]
        year = 1900 + int(code[:2]) if int(code[:2]) >= 90 else 2000 + int(code[:2])
        if year < 1993 or year > 2025:
            continue
        raw = pd.read_csv(path)
        get = lambda name: raw[name] if name in raw.columns else pd.Series(np.nan, index=raw.index)
        frame = pd.DataFrame(
            {
                "season_start": year,
                "match_date": pd.to_datetime(get("Date"), errors="coerce"),
                "matchday": np.nan,
                "home_team": get("HomeTeam").map(canonical_team),
                "away_team": get("AwayTeam").map(canonical_team),
                "home_goals": pd.to_numeric(get("FTHG"), errors="coerce"),
                "away_goals": pd.to_numeric(get("FTAG"), errors="coerce"),
                "ht_home_goals": pd.to_numeric(get("HTHG"), errors="coerce"),
                "ht_away_goals": pd.to_numeric(get("HTAG"), errors="coerce"),
                "referee": get("Referee"),
                "home_shots": pd.to_numeric(get("HS"), errors="coerce"),
                "away_shots": pd.to_numeric(get("AS"), errors="coerce"),
                "home_shots_on_target": pd.to_numeric(get("HST"), errors="coerce"),
                "away_shots_on_target": pd.to_numeric(get("AST"), errors="coerce"),
                "home_fouls": pd.to_numeric(get("HF"), errors="coerce"),
                "away_fouls": pd.to_numeric(get("AF"), errors="coerce"),
                "home_corners": pd.to_numeric(get("HC"), errors="coerce"),
                "away_corners": pd.to_numeric(get("AC"), errors="coerce"),
                "home_yellow": pd.to_numeric(get("HY"), errors="coerce"),
                "away_yellow": pd.to_numeric(get("AY"), errors="coerce"),
                "home_red": pd.to_numeric(get("HR"), errors="coerce"),
                "away_red": pd.to_numeric(get("AR"), errors="coerce"),
                "result_source": "Football-Data.co.uk/Datahub",
            }
        )
        frames.append(frame)

    league = pd.concat(frames, ignore_index=True)
    league = league.dropna(subset=["match_date", "home_team", "away_team", "home_goals", "away_goals"])
    league = league.drop_duplicates(
        ["season_start", "match_date", "home_team", "away_team", "home_goals", "away_goals"],
        keep="first",
    )
    league["home_goals"] = league["home_goals"].astype(int)
    league["away_goals"] = league["away_goals"].astype(int)
    league["season"] = league["season_start"].map(season_label)
    league["result_code"] = np.select(
        [league.home_goals.gt(league.away_goals), league.home_goals.lt(league.away_goals)],
        ["H", "A"],
        default="D",
    )
    league = league.sort_values(["season_start", "match_date", "home_team"]).reset_index(drop=True)
    league["match_id"] = [f"DE1_{s}_{i:03d}" for s, i in zip(league.season_start, league.groupby("season_start").cumcount() + 1)]
    return league


def build_bayern_matches(league: pd.DataFrame) -> pd.DataFrame:
    b = league[(league.home_team == "Bayern München") | (league.away_team == "Bayern München")].copy()
    b["venue"] = np.where(b.home_team.eq("Bayern München"), "Home", "Away")
    is_home = b.venue.eq("Home")
    pairs = {
        "opponent": ("away_team", "home_team"),
        "goals_for": ("home_goals", "away_goals"),
        "goals_against": ("away_goals", "home_goals"),
        "ht_goals_for": ("ht_home_goals", "ht_away_goals"),
        "ht_goals_against": ("ht_away_goals", "ht_home_goals"),
        "shots_for": ("home_shots", "away_shots"),
        "shots_against": ("away_shots", "home_shots"),
        "shots_on_target_for": ("home_shots_on_target", "away_shots_on_target"),
        "shots_on_target_against": ("away_shots_on_target", "home_shots_on_target"),
        "fouls_for": ("home_fouls", "away_fouls"),
        "fouls_against": ("away_fouls", "home_fouls"),
        "corners_for": ("home_corners", "away_corners"),
        "corners_against": ("away_corners", "home_corners"),
        "yellow_for": ("home_yellow", "away_yellow"),
        "yellow_against": ("away_yellow", "home_yellow"),
        "red_for": ("home_red", "away_red"),
        "red_against": ("away_red", "home_red"),
    }
    for target, (home_col, away_col) in pairs.items():
        b[target] = np.where(is_home, b[home_col], b[away_col])
    b["result"] = np.select([b.goals_for.gt(b.goals_against), b.goals_for.lt(b.goals_against)], ["Win", "Loss"], default="Draw")
    b["points"] = b["result"].map({"Win": 3, "Draw": 1, "Loss": 0})
    b["goal_difference"] = b.goals_for - b.goals_against
    b["clean_sheet"] = b.goals_against.eq(0)
    b["bayern_match_number"] = b.groupby("season_start").cumcount() + 1
    b["has_match_detail"] = b["shots_for"].notna()
    keep = [
        "match_id", "season", "season_start", "match_date", "bayern_match_number", "matchday",
        "venue", "opponent", "home_team", "away_team", "goals_for", "goals_against", "result",
        "points", "goal_difference", "clean_sheet", "ht_goals_for", "ht_goals_against", "referee",
        "shots_for", "shots_against", "shots_on_target_for", "shots_on_target_against", "fouls_for",
        "fouls_against", "corners_for", "corners_against", "yellow_for", "yellow_against", "red_for",
        "red_against", "has_match_detail", "result_source",
    ]
    return b[keep].sort_values("match_date").reset_index(drop=True)


def build_shot_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    for path in sorted((SOURCES / "understat_shots" / "datasets" / "bundesliga").glob("shots_bundesliga_*.csv")):
        raw = pd.read_csv(path)
        raw = raw[raw.h_team.astype(str).str.contains("Bayern", case=False, na=False) | raw.a_team.astype(str).str.contains("Bayern", case=False, na=False)].copy()
        raw["season_start"] = pd.to_numeric(raw["season"], errors="coerce").astype("Int64")
        raw["season"] = raw["season_start"].map(lambda x: season_label(int(x)))
        raw["match_date"] = pd.to_datetime(raw["date"], errors="coerce").dt.normalize()
        raw["home_team"] = raw["h_team"].map(canonical_team)
        raw["away_team"] = raw["a_team"].map(canonical_team)
        raw["is_bayern_shot"] = np.where(
            raw.h_a.eq("h"), raw.home_team.eq("Bayern München"), raw.away_team.eq("Bayern München")
        )
        raw["shot_team"] = np.where(raw.h_a.eq("h"), raw.home_team, raw.away_team)
        raw["opponent"] = np.where(raw.home_team.eq("Bayern München"), raw.away_team, raw.home_team)
        frames.append(raw)
    shots = pd.concat(frames, ignore_index=True)
    shots["is_on_target"] = shots["result"].isin(["Goal", "SavedShot"])
    shots["xG"] = pd.to_numeric(shots["xG"], errors="coerce")

    grouped = (
        shots.groupby(["season_start", "match_date", "home_team", "away_team", "is_bayern_shot"], as_index=False)
        .agg(shots=("id", "count"), shots_on_target=("is_on_target", "sum"), xg=("xG", "sum"))
    )
    bfor = grouped[grouped.is_bayern_shot].drop(columns="is_bayern_shot").rename(
        columns={"shots": "understat_shots_for", "shots_on_target": "understat_sot_for", "xg": "xg_for"}
    )
    bagainst = grouped[~grouped.is_bayern_shot].drop(columns="is_bayern_shot").rename(
        columns={"shots": "understat_shots_against", "shots_on_target": "understat_sot_against", "xg": "xg_against"}
    )
    match_xg = bfor.merge(bagainst, on=["season_start", "match_date", "home_team", "away_team"], how="outer")
    shot_keep = [
        "season", "season_start", "match_date", "match_id", "home_team", "away_team", "opponent",
        "is_bayern_shot", "shot_team", "minute", "player", "player_assisted", "result", "situation",
        "shotType", "lastAction", "X", "Y", "xG",
    ]
    return shots[shot_keep].sort_values(["match_date", "minute"]), match_xg


def league_table(league: pd.DataFrame, year: int) -> pd.DataFrame:
    season = league[league.season_start.eq(year)]
    records = []
    win_points = 2 if year < 1995 else 3
    for team in sorted(set(season.home_team) | set(season.away_team)):
        home = season[season.home_team.eq(team)]
        away = season[season.away_team.eq(team)]
        gf = int(home.home_goals.sum() + away.away_goals.sum())
        ga = int(home.away_goals.sum() + away.home_goals.sum())
        wins = int((home.home_goals > home.away_goals).sum() + (away.away_goals > away.home_goals).sum())
        draws = int((home.home_goals == home.away_goals).sum() + (away.away_goals == away.home_goals).sum())
        games = len(home) + len(away)
        records.append({"team": team, "games": games, "wins": wins, "draws": draws, "losses": games-wins-draws, "goals_for": gf, "goals_against": ga, "goal_difference": gf-ga, "table_points": wins*win_points+draws})
    table = pd.DataFrame(records).sort_values(["table_points", "goal_difference", "goals_for"], ascending=False).reset_index(drop=True)
    table["rank"] = table.index + 1
    return table


def build_season_summary(league: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year, group in matches.groupby("season_start"):
        table = league_table(league, int(year))
        team_row = table[table.team.eq("Bayern München")].iloc[0]
        rows.append(
            {
                "season": season_label(int(year)), "season_start": int(year), "rank": int(team_row["rank"]),
                "champion": bool(team_row["rank"] == 1), "matches": len(group),
                "wins": int(group.result.eq("Win").sum()), "draws": int(group.result.eq("Draw").sum()),
                "losses": int(group.result.eq("Loss").sum()), "goals_for": int(group.goals_for.sum()),
                "goals_against": int(group.goals_against.sum()), "goal_difference": int(group.goal_difference.sum()),
                "points_3pt_basis": int(group.points.sum()), "points_per_game": group.points.mean(),
                "clean_sheets": int(group.clean_sheet.sum()), "avg_shots_for": group.shots_for.mean(),
                "avg_shots_against": group.shots_against.mean(), "avg_xg_for": group.xg_for.mean() if "xg_for" in group else np.nan,
                "avg_xg_against": group.xg_against.mean() if "xg_against" in group else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("season_start")


def load_fbref_2023() -> pd.DataFrame:
    base = SOURCES / "kaggle" / "2023_24_bayern" / "2023-2024" / "Bundesliga" / "Bayern Munich"
    players = pd.read_csv(base / "players.csv")
    passing = pd.read_csv(base / "passing.csv")
    shooting = pd.read_csv(base / "shooting.csv")
    defense = pd.read_csv(base / "defensive_actions.csv")
    misc = pd.read_csv(base / "miscellaneous_stats.csv")
    players = players[~players["Player"].isin(["Squad Total", "Opponent Total"])].copy()
    out = players[["Player", "Nation", "Pos", "Age", "Playing Time MP", "Playing Time Starts", "Playing Time Min", "Performance Gls", "Performance Ast"]].copy()
    out = out.merge(passing[["Player", "Total Cmp", "Total Att", "Total Cmp%", "Expected xA", "KP", "PrgP"]], on="Player", how="left")
    out = out.merge(shooting[["Player", "Standard Sh", "Standard SoT", "Expected xG"]], on="Player", how="left")
    out = out.merge(defense[["Player", "Tackles TklW", "Int"]], on="Player", how="left")
    out = out.merge(misc[["Player", "Performance Crs"]], on="Player", how="left")
    out["season"] = "2023/24"
    out["season_start"] = 2023
    return out.rename(columns={
        "Player":"player", "Nation":"nationality", "Pos":"position_fbref", "Age":"age", "Playing Time MP":"fb_matches",
        "Playing Time Starts":"starts", "Playing Time Min":"fb_minutes", "Total Cmp":"passes_completed",
        "Performance Gls":"fb_goals", "Performance Ast":"fb_assists",
        "Total Att":"passes_attempted", "Total Cmp%":"pass_completion_pct", "Expected xA":"fb_xa", "KP":"fb_key_passes",
        "PrgP":"progressive_passes", "Standard Sh":"fb_shots", "Standard SoT":"shots_on_target", "Expected xG":"fb_xg",
        "Tackles TklW":"tackles_won", "Int":"interceptions", "Performance Crs":"crosses",
    })


def load_fbref_2024() -> pd.DataFrame:
    path = SOURCES / "kaggle" / "2024_25" / "players_data-2024_2025.csv"
    raw = pd.read_csv(path)
    raw = raw[raw.Squad.astype(str).str.contains("Bayern", case=False, na=False)].copy()
    cols = {
        "Player":"player", "Nation":"nationality", "Pos":"position_fbref", "Age":"age", "MP":"fb_matches", "Starts":"starts",
        "Min":"fb_minutes", "Cmp":"passes_completed", "Att":"passes_attempted", "Cmp%":"pass_completion_pct",
        "Gls":"fb_goals", "Ast":"fb_assists",
        "xA":"fb_xa", "KP":"fb_key_passes", "PrgP_stats_passing":"progressive_passes", "Sh":"fb_shots",
        "SoT":"shots_on_target", "xG":"fb_xg", "TklW":"tackles_won", "Int":"interceptions", "Crs":"crosses",
    }
    out = raw[list(cols)].rename(columns=cols)
    out["season"] = "2024/25"
    out["season_start"] = 2024
    return out


def load_current_extra() -> pd.DataFrame:
    path = WORKSPACE / "work" / "bundesliga_streamlit_github" / "data" / "04_players_2025_26_clean.csv"
    raw = pd.read_csv(path)
    raw = raw[raw.club.astype(str).str.contains("Bayern", case=False, na=False)].copy()
    cols = ["player", "nationality_code", "position_raw", "age", "matches", "starts", "minutes", "goals", "assists", "shots", "shots_on_target", "crosses", "tackles_won", "interceptions"]
    out = raw[cols].rename(columns={"nationality_code":"nationality", "minutes":"fb_minutes"})
    out = out.rename(columns={"position_raw":"position_fbref", "matches":"fb_matches", "goals":"fb_goals", "assists":"fb_assists", "shots":"fb_shots"})
    out["season"] = "2025/26"
    out["season_start"] = 2025
    return out


def build_player_seasons() -> pd.DataFrame:
    under = pd.read_csv(SOURCES / "understat_players" / "understat_players_aggregated_2014_td.csv")
    under = under[
        under.league.eq("Bundesliga")
        & under.team_title.astype(str).str.fullmatch("Bayern Munich", case=False, na=False)
        & under.year.between(2014, 2025)
    ].copy()
    out = under.rename(columns={
        "id":"player_id", "player_name":"player", "team_title":"club", "year":"season_start", "time":"minutes",
        "xA":"xa", "xG":"xg", "key_passes":"key_passes", "xGChain":"xg_chain", "xGBuildup":"xg_buildup",
    })[[
        "player_id", "player", "club", "season", "season_start", "position", "primary_position", "games", "minutes",
        "goals", "assists", "shots", "xg", "npxG", "xa", "key_passes", "xg_chain", "xg_buildup", "yellow_cards", "red_cards",
    ]]
    out["player_key"] = out.player.map(norm_text)

    extras = pd.concat([load_fbref_2023(), load_fbref_2024(), load_current_extra()], ignore_index=True, sort=False)
    extras["player_key"] = extras.player.map(norm_text)
    extras = extras.drop_duplicates(["season_start", "player_key"], keep="first")
    existing_keys = set(zip(out.season_start, out.player_key))
    extra_only = extras[[key not in existing_keys for key in zip(extras.season_start, extras.player_key)]].copy()
    drop = ["player", "season"]
    out = out.merge(extras.drop(columns=drop), on=["season_start", "player_key"], how="left")
    if not extra_only.empty:
        appended = pd.DataFrame({
            "player_id": pd.NA,
            "player": extra_only["player"],
            "club": "Bayern Munich",
            "season": extra_only["season"],
            "season_start": extra_only["season_start"],
            "position": extra_only.get("position_fbref"),
            "primary_position": extra_only.get("position_fbref").astype(str).str.split(",").str[0].str[0],
            "games": extra_only.get("fb_matches"),
            "minutes": extra_only.get("fb_minutes"),
            "goals": extra_only.get("fb_goals"),
            "assists": extra_only.get("fb_assists"),
            "shots": extra_only.get("fb_shots"),
            "xg": np.nan,
            "npxG": np.nan,
            "xa": np.nan,
            "key_passes": extra_only.get("fb_key_passes"),
            "xg_chain": np.nan,
            "xg_buildup": np.nan,
            "yellow_cards": np.nan,
            "red_cards": np.nan,
            "player_key": extra_only["player_key"],
        })
        for col in extras.columns:
            if col not in appended.columns and col not in {"season"}:
                appended[col] = extra_only[col].values
        out = pd.concat([out, appended], ignore_index=True, sort=False)
    out["games"] = pd.to_numeric(out["games"], errors="coerce").fillna(pd.to_numeric(out.get("fb_matches"), errors="coerce"))
    out["goals"] = pd.to_numeric(out["goals"], errors="coerce").fillna(pd.to_numeric(out.get("fb_goals"), errors="coerce"))
    out["assists"] = pd.to_numeric(out["assists"], errors="coerce").fillna(pd.to_numeric(out.get("fb_assists"), errors="coerce"))
    out["shots"] = pd.to_numeric(out["shots"], errors="coerce").fillna(pd.to_numeric(out.get("fb_shots"), errors="coerce"))
    out["nationality"] = out.get("nationality")
    out["age"] = pd.to_numeric(out.get("age"), errors="coerce")
    out["starts"] = pd.to_numeric(out.get("starts"), errors="coerce")
    out["minutes"] = pd.to_numeric(out["minutes"], errors="coerce")
    out["nineties"] = out.minutes / 90
    for col in ["goals", "assists", "shots", "xg", "xa", "key_passes", "passes_completed", "passes_attempted", "progressive_passes", "shots_on_target", "crosses", "tackles_won", "interceptions"]:
        if col not in out:
            out[col] = np.nan
        out[f"{col}_per90"] = np.where(out.nineties.gt(0), pd.to_numeric(out[col], errors="coerce") / out.nineties, np.nan)
    out["pass_completion_pct"] = pd.to_numeric(out.get("pass_completion_pct"), errors="coerce")
    out["has_advanced_attack"] = out.xg.notna()
    out["has_full_passing"] = out.passes_attempted.notna()
    out["data_source"] = "Understat player seasons"
    out.loc[out.has_full_passing, "data_source"] += " + FBref snapshot"
    order = [
        "season", "season_start", "player_id", "player", "nationality", "position", "primary_position", "age", "games", "starts",
        "minutes", "nineties", "goals", "assists", "shots", "shots_on_target", "xg", "npxG", "xa", "key_passes",
        "passes_completed", "passes_attempted", "pass_completion_pct", "progressive_passes", "crosses", "tackles_won", "interceptions",
        "xg_chain", "xg_buildup", "yellow_cards", "red_cards", "goals_per90", "assists_per90", "shots_per90", "xg_per90", "xa_per90",
        "key_passes_per90", "passes_completed_per90", "passes_attempted_per90", "progressive_passes_per90", "has_advanced_attack",
        "has_full_passing", "data_source",
    ]
    return out[order].sort_values(["season_start", "minutes"], ascending=[True, False]).reset_index(drop=True)


def build_availability(matches: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year, group in matches.groupby("season_start"):
        pg = players[players.season_start.eq(year)]
        rows.append({
            "season": season_label(int(year)), "season_start": int(year), "match_results": True,
            "match_shots_cards": bool(group.has_match_detail.any()), "match_xg": bool(group.xg_for.notna().any()),
            "player_xg_xa_shots": bool(pg.has_advanced_attack.any()), "player_full_passing": bool(pg.has_full_passing.any()),
            "bayern_matches": len(group), "players": len(pg),
        })
    out = pd.DataFrame(rows)
    out["coverage_note"] = np.select(
        [out.player_full_passing, out.player_xg_xa_shots, out.match_shots_cards],
        ["전체 패스 + 선수 고급 공격 지표", "선수 xG·xA·슈팅·키패스", "경기 슈팅·카드·코너"],
        default="경기 결과·득점",
    )
    return out


def build_rivals(matches: pd.DataFrame) -> pd.DataFrame:
    return (
        matches.groupby("opponent", as_index=False)
        .agg(
            games=("match_id", "count"), wins=("result", lambda s: int(s.eq("Win").sum())),
            draws=("result", lambda s: int(s.eq("Draw").sum())), losses=("result", lambda s: int(s.eq("Loss").sum())),
            goals_for=("goals_for", "sum"), goals_against=("goals_against", "sum"), first_meeting=("match_date", "min"),
            latest_meeting=("match_date", "max"),
        )
        .assign(win_rate=lambda d: d.wins / d.games * 100, goal_difference=lambda d: d.goals_for - d.goals_against)
        .sort_values("games", ascending=False)
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    league = load_league_matches()
    matches = build_bayern_matches(league)
    shots, match_xg = build_shot_data()
    matches["match_date"] = pd.to_datetime(matches.match_date).dt.normalize()
    matches = matches.merge(match_xg, on=["season_start", "match_date", "home_team", "away_team"], how="left")
    matches["has_xg"] = matches.xg_for.notna()
    players = build_player_seasons()
    seasons = build_season_summary(league, matches)
    availability = build_availability(matches, players)
    rivals = build_rivals(matches)

    matches.to_csv(OUT / "01_bayern_matches_1990_2026.csv", index=False, encoding="utf-8-sig")
    seasons.to_csv(OUT / "02_bayern_season_summary.csv", index=False, encoding="utf-8-sig")
    rivals.to_csv(OUT / "03_bayern_rival_summary.csv", index=False, encoding="utf-8-sig")
    players.to_csv(OUT / "04_bayern_player_seasons_2014_2026.csv", index=False, encoding="utf-8-sig")
    players[players.has_full_passing].to_csv(OUT / "05_bayern_player_passing_2023_2025.csv", index=False, encoding="utf-8-sig")
    shots.to_csv(OUT / "06_bayern_shot_events_2014_2022.csv", index=False, encoding="utf-8-sig")
    availability.to_csv(OUT / "07_data_availability_by_season.csv", index=False, encoding="utf-8-sig")

    sources = pd.DataFrame([
        ["League results 1990/91-1992/93", "AllBundesligaGamesEver (Kicker-derived)", "https://github.com/thomascamminady/AllBundesligaGamesEver"],
        ["League results and match statistics 1993/94-2025/26", "Football-Data.co.uk via Datahub", "https://github.com/datasets/football-datasets"],
        ["Player xG/xA/shots/key passes 2014/15-2025/26", "Understat aggregated dataset", "https://github.com/vibedatascience/understat_players_aggregated"],
        ["Shot events and match xG 2014/15-2021/22", "Understat shots dataset", "https://github.com/douglasbc/scraping-understat-dataset"],
        ["Full player passing 2023/24", "FBref snapshot via Kaggle", "https://www.kaggle.com/datasets/marcodiomedi/teams-and-players-stats-from-fbref"],
        ["Full player passing 2024/25", "FBref snapshot via Kaggle", "https://www.kaggle.com/datasets/hubertsidorowicz/football-players-stats-2024-2025"],
        ["Current player basics 2025/26", "FBref snapshot + Understat", "https://www.kaggle.com/datasets/hubertsidorowicz/football-players-stats-2025-2026"],
    ], columns=["coverage", "source", "url"])
    sources.to_csv(OUT / "08_source_manifest.csv", index=False, encoding="utf-8-sig")

    assert matches.season_start.min() == 1990 and matches.season_start.max() == 2025
    expected_games = matches.season_start.map(lambda year: 38 if year == 1991 else 34)
    assert matches.groupby("season_start").size().to_dict() == expected_games.groupby(matches.season_start).first().to_dict()
    assert matches.match_id.is_unique
    assert players.season_start.min() == 2014 and players.season_start.max() == 2025
    assert availability.match_results.all()
    print(f"Built {len(matches):,} Bayern matches, {len(players):,} player-seasons and {len(shots):,} shot events.")


if __name__ == "__main__":
    main()

"""Build the FC Bayern first-team player archive for 1990/91-2025/26.

The archive is limited to senior men's players with at least one competitive
first-team appearance in a season.  Transfermarkt season-performance pages are
used for the all-competition appearance totals; the existing Understat/FBref
tables remain the source for recent advanced metrics.

Run from the project root with::

    python scripts/build_player_archive.py

Downloaded HTML is cached outside the deployable project in
``../sources/bayern_players/transfermarkt_seasons``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import time
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd
from lxml import html


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
SOURCE_ROOT = WORKSPACE / "sources" / "bayern_players"
HTML_CACHE = SOURCE_ROOT / "transfermarkt_seasons"
PROFILE_PATH = SOURCE_ROOT / "player_profiles.csv"
DATA = ROOT / "data"

START_SEASON = 1990
END_SEASON = 2025
BASE_URL = (
    "https://www.transfermarkt.us/bayern-munich/leistungsdaten/"
    "verein/27/reldata/%26{season}/plus/1"
)

ADVANCED_NAME_ALIASES = {
    "barandiaye": "barasapokondiaye",
    "daviddaiber": "davidsantosdaiber",
    "dayotchanculleupamecano": "dayotupamecano",
    "josereina": "pepereina",
    "kimminjae": "minjaekim",
    "kwasiokyerewriedt": "kwasiwriedt",
    "larslukasmai": "lukasmai",
    "matteovinlof": "matteoperezvinlof",
    "nianzoukouassi": "tanguynianzou",
    "serdartasci": "serdartasc",
}


@dataclass(frozen=True)
class PlayerSeason:
    season: str
    season_start: int
    player_id: int
    player: str
    position: str
    position_group: str
    age: int | None
    nationality: str
    squad_selections: int
    appearances: int
    goals: int
    assists: int
    yellow_cards: int
    second_yellow_cards: int
    red_cards: int
    substitutions_on: int
    substitutions_off: int
    points_per_game: float | None
    minutes: int
    data_source: str


def season_label(year: int) -> str:
    return f"{year}/{str(year + 1)[-2:]}"


def name_key(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def int_value(value: object) -> int:
    text = str(value).strip()
    if not text or text == "-" or text.lower().startswith(("not used", "not in squad")):
        return 0
    match = re.search(r"-?\d[\d.,]*", text)
    if not match:
        return 0
    return int(re.sub(r"[^0-9-]", "", match.group()))


def float_value(value: object) -> float | None:
    text = str(value).strip().replace(",", ".")
    if not text or text == "-":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def position_group(position: str) -> str:
    value = position.lower()
    if "goalkeeper" in value:
        return "GK"
    if any(x in value for x in ("back", "defender", "sweeper")):
        return "DF"
    if "midfield" in value:
        return "MF"
    return "FW"


def fetch_season(year: int, refresh: bool = False) -> Path:
    HTML_CACHE.mkdir(parents=True, exist_ok=True)
    path = HTML_CACHE / f"bayern_{year}_{year + 1}.html"
    if path.exists() and path.stat().st_size > 40_000 and not refresh:
        return path

    url = BASE_URL.format(season=year)
    request = Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; academic football data project)",
            "Accept-Language": "en-US,en;q=0.9",
        },
    )
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            with urlopen(request, timeout=45) as response:
                payload = response.read()
            if len(payload) < 40_000:
                raise RuntimeError(f"Unexpected response size: {len(payload)} bytes")
            path.write_bytes(payload)
            return path
        except (HTTPError, URLError, TimeoutError, RuntimeError) as exc:
            last_error = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Could not download {url}: {last_error}")


def parse_season(path: Path, year: int) -> list[PlayerSeason]:
    document = html.parse(str(path))
    tables = document.xpath(
        '//table[contains(concat(" ", normalize-space(@class), " "), " items ")]'
    )
    if not tables:
        raise ValueError(f"Player table not found: {path}")

    records: list[PlayerSeason] = []
    for row in tables[0].xpath(".//tbody/tr"):
        cells = row.xpath("./td")
        link = row.xpath('.//a[contains(@href, "/profil/spieler/")][1]')
        if len(cells) < 15 or not link:
            continue

        href = link[0].get("href", "")
        id_match = re.search(r"/spieler/(\d+)", href)
        if not id_match:
            continue
        player_id = int(id_match.group(1))
        player = link[0].get("title") or link[0].text_content().strip()
        position = (cells[0].get("title") or "Unknown").strip()
        nationality = ", ".join(
            dict.fromkeys(
                x.strip()
                for x in cells[3].xpath(".//img/@title")
                if x and x.strip()
            )
        )

        age_text = cells[2].text_content().strip()
        age = int_value(age_text) if age_text not in {"", "-"} else None
        appearances = int_value(cells[5].text_content())
        if appearances <= 0:
            continue

        records.append(
            PlayerSeason(
                season=season_label(year),
                season_start=year,
                player_id=player_id,
                player=player,
                position=position,
                position_group=position_group(position),
                age=age,
                nationality=nationality,
                squad_selections=int_value(cells[4].text_content()),
                appearances=appearances,
                goals=int_value(cells[6].text_content()),
                assists=int_value(cells[7].text_content()),
                yellow_cards=int_value(cells[8].text_content()),
                second_yellow_cards=int_value(cells[9].text_content()),
                red_cards=int_value(cells[10].text_content()),
                substitutions_on=int_value(cells[11].text_content()),
                substitutions_off=int_value(cells[12].text_content()),
                points_per_game=float_value(cells[13].text_content()),
                minutes=int_value(cells[14].text_content()),
                data_source="Transfermarkt public season performance page",
            )
        )
    if not records:
        raise ValueError(f"No players with an appearance parsed from {path}")
    return records


def load_profiles(player_ids: set[int]) -> pd.DataFrame:
    wanted = [
        "player_id",
        "date_of_birth",
        "citizenship",
        "height",
        "foot",
        "current_club_name",
        "player_image_url",
    ]
    chunks = []
    for chunk in pd.read_csv(PROFILE_PATH, usecols=wanted, chunksize=25_000):
        selected = chunk[chunk.player_id.isin(player_ids)]
        if not selected.empty:
            chunks.append(selected)
    if not chunks:
        return pd.DataFrame(columns=wanted)
    profiles = pd.concat(chunks, ignore_index=True).drop_duplicates("player_id")
    profiles["date_of_birth"] = pd.to_datetime(profiles["date_of_birth"], errors="coerce")
    profiles["height"] = pd.to_numeric(profiles["height"], errors="coerce")
    profiles.loc[profiles.height.le(0), "height"] = pd.NA
    return profiles


def build_archive(history: pd.DataFrame, profiles: pd.DataFrame) -> pd.DataFrame:
    latest = (
        history.sort_values(["season_start", "appearances"])
        .groupby("player_id", as_index=False)
        .tail(1)
        .set_index("player_id")
    )
    archive = (
        history.groupby("player_id", as_index=False)
        .agg(
            first_season_start=("season_start", "min"),
            last_season_start=("season_start", "max"),
            seasons=("season_start", "nunique"),
            appearances=("appearances", "sum"),
            goals=("goals", "sum"),
            assists=("assists", "sum"),
            minutes=("minutes", "sum"),
            yellow_cards=("yellow_cards", "sum"),
            red_cards=("red_cards", "sum"),
        )
        .set_index("player_id")
    )
    for column in ["player", "position", "position_group", "nationality"]:
        archive[column] = latest[column]
    archive = archive.reset_index()
    archive["first_season"] = archive.first_season_start.map(season_label)
    archive["last_season"] = archive.last_season_start.map(season_label)
    archive = archive.merge(profiles, on="player_id", how="left")
    archive["date_of_birth"] = pd.to_datetime(archive.date_of_birth, errors="coerce").dt.date

    advanced = pd.read_csv(DATA / "04_bayern_player_seasons_2014_2026.csv")
    advanced = advanced[(advanced.games.fillna(0) > 0) | (advanced.minutes.fillna(0) > 0)].copy()
    advanced["name_key"] = advanced.player.map(name_key).replace(ADVANCED_NAME_ALIASES)
    advanced_range = (
        advanced[advanced.has_advanced_attack]
        .groupby("name_key", as_index=False)
        .agg(
            advanced_first_start=("season_start", "min"),
            advanced_last_start=("season_start", "max"),
        )
    )
    archive["name_key"] = archive.player.map(name_key)
    archive = archive.merge(advanced_range, on="name_key", how="left")
    archive["has_advanced_data"] = archive.advanced_first_start.notna()
    archive["advanced_first_season"] = archive.advanced_first_start.map(
        lambda x: season_label(int(x)) if pd.notna(x) else pd.NA
    )
    archive["advanced_last_season"] = archive.advanced_last_start.map(
        lambda x: season_label(int(x)) if pd.notna(x) else pd.NA
    )
    archive = archive.drop(columns=["advanced_first_start", "advanced_last_start", "name_key"])
    order = [
        "player_id", "player", "position", "position_group", "nationality",
        "date_of_birth", "height", "foot", "first_season", "last_season",
        "first_season_start", "last_season_start", "seasons", "appearances",
        "goals", "assists", "minutes", "yellow_cards", "red_cards",
        "has_advanced_data", "advanced_first_season", "advanced_last_season",
        "current_club_name", "player_image_url",
    ]
    return archive[order].sort_values(["appearances", "goals"], ascending=False).reset_index(drop=True)


def update_governance_tables(history: pd.DataFrame) -> None:
    availability_path = DATA / "07_data_availability_by_season.csv"
    availability = pd.read_csv(availability_path)
    counts = history.groupby("season_start").player_id.nunique()
    availability["player_archive"] = True
    availability["players"] = availability.season_start.map(counts).fillna(0).astype(int)
    availability["coverage_note"] = availability.coverage_note.map(
        lambda value: f"선수 명단·출전 + {value}"
    )
    availability.to_csv(availability_path, index=False, encoding="utf-8-sig")

    manifest_path = DATA / "08_source_manifest.csv"
    manifest = pd.read_csv(manifest_path)
    manifest = manifest[~manifest.coverage.str.contains("first-team player", case=False, na=False)]
    player_source = pd.DataFrame(
        [{
            "coverage": "First-team player seasons and all-competition appearances 1990/91-2025/26",
            "source": "Transfermarkt public season performance pages",
            "url": "https://www.transfermarkt.us/bayern-munich/leistungsdaten/verein/27",
        }]
    )
    pd.concat([manifest, player_source], ignore_index=True).to_csv(
        manifest_path, index=False, encoding="utf-8-sig"
    )


def main() -> None:
    rows: list[PlayerSeason] = []
    for index, year in enumerate(range(START_SEASON, END_SEASON + 1), start=1):
        path = fetch_season(year)
        parsed = parse_season(path, year)
        rows.extend(parsed)
        print(
            f"[{index:02d}/{END_SEASON - START_SEASON + 1}] "
            f"{season_label(year)}: {len(parsed)} players",
            flush=True,
        )
        time.sleep(0.35)

    history = pd.DataFrame([row.__dict__ for row in rows])
    history = history.sort_values(["season_start", "appearances", "player"], ascending=[True, False, True])
    profiles = load_profiles(set(history.player_id.astype(int)))
    archive = build_archive(history, profiles)

    DATA.mkdir(parents=True, exist_ok=True)
    history.to_csv(DATA / "11_bayern_player_season_history_1990_2026.csv", index=False)
    archive.to_csv(DATA / "12_bayern_player_archive_1990_2026.csv", index=False)
    update_governance_tables(history)
    print(
        f"Saved {len(history):,} player-seasons and {len(archive):,} unique players.",
        flush=True,
    )


if __name__ == "__main__":
    main()

from __future__ import annotations

import base64
import html as html_lib
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ASSETS = ROOT / "assets"

RED = "#dc052d"
BLUE = "#2d8fd5"
INK = "#f5f7fb"
MUTED = "#aab4c3"
GRID = "rgba(255,255,255,.10)"

KO_COLUMNS = {
    "match_id": "경기 ID", "season": "시즌", "season_start": "시즌 시작연도",
    "match_date": "경기일", "bayern_match_number": "시즌 경기번호", "matchday": "라운드",
    "venue": "홈·원정", "opponent": "상대팀", "opponent_crest": "구단 마크", "home_team": "홈팀", "away_team": "원정팀",
    "goals_for": "득점", "goals_against": "실점", "result": "경기 결과",
    "points": "승점", "goal_difference": "득실차", "clean_sheet": "무실점 경기",
    "ht_goals_for": "전반 득점", "ht_goals_against": "전반 실점", "referee": "주심",
    "shots_for": "슈팅", "shots_against": "피슈팅",
    "shots_on_target_for": "유효슈팅", "shots_on_target_against": "상대 유효슈팅",
    "fouls_for": "파울", "fouls_against": "상대 파울",
    "corners_for": "코너킥", "corners_against": "상대 코너킥",
    "yellow_for": "경고", "yellow_against": "상대 경고",
    "red_for": "퇴장", "red_against": "상대 퇴장",
    "has_match_detail": "경기 상세 제공", "result_source": "결과 출처",
    "understat_shots_for": "슈팅(Understat)", "understat_sot_for": "유효슈팅(Understat)",
    "xg_for": "xG", "understat_shots_against": "상대 슈팅(Understat)",
    "understat_sot_against": "상대 유효슈팅(Understat)", "xg_against": "상대 xG", "has_xg": "xG 제공",
    "rank": "최종 순위", "champion": "우승", "matches": "경기수", "games": "경기수",
    "wins": "승", "draws": "무", "losses": "패", "points_3pt_basis": "승점(3점제)",
    "points_per_game": "경기당 승점", "clean_sheets": "무실점 경기수",
    "avg_shots_for": "평균 슈팅", "avg_shots_against": "평균 피슈팅",
    "avg_xg_for": "평균 xG", "avg_xg_against": "평균 피xG",
    "first_meeting": "첫 맞대결", "latest_meeting": "최근 맞대결", "win_rate": "승률(%)",
    "player_id": "선수 ID", "player": "선수", "nationality": "국적", "position": "포지션",
    "primary_position": "주 포지션", "position_group": "포지션", "age": "나이",
    "starts": "선발", "minutes": "출전시간(분)", "nineties": "90분 환산 경기",
    "goals": "득점", "assists": "도움", "shots": "슈팅", "shots_on_target": "유효슈팅",
    "xg": "xG", "npxG": "페널티 제외 xG", "xa": "xA", "key_passes": "키패스",
    "passes_completed": "패스 성공", "passes_attempted": "패스 시도",
    "pass_completion_pct": "패스 성공률(%)", "progressive_passes": "전진 패스", "crosses": "크로스",
    "tackles_won": "태클 성공", "interceptions": "인터셉트", "xg_chain": "xG 체인", "xg_buildup": "xG 빌드업",
    "yellow_cards": "경고", "second_yellow_cards": "경고 누적 퇴장", "red_cards": "퇴장",
    "goals_per90": "90분당 득점", "assists_per90": "90분당 도움", "shots_per90": "90분당 슈팅",
    "xg_per90": "90분당 xG", "xa_per90": "90분당 xA", "key_passes_per90": "90분당 키패스",
    "passes_completed_per90": "90분당 패스 성공", "passes_attempted_per90": "90분당 패스 시도",
    "progressive_passes_per90": "90분당 전진 패스", "has_advanced_attack": "공격 고급지표 제공",
    "has_full_passing": "전체 패스 제공", "data_source": "데이터 출처",
    "date_of_birth": "생년월일", "height": "키(cm)", "foot": "주발",
    "first_season": "첫 시즌", "last_season": "마지막 시즌", "seasons": "시즌 수",
    "appearances": "공식전 출전", "squad_selections": "명단 포함", "substitutions_on": "교체 투입",
    "substitutions_off": "교체 아웃", "has_advanced_data": "고급지표 연결",
    "advanced_first_season": "고급지표 첫 시즌", "advanced_last_season": "고급지표 마지막 시즌",
    "current_club_name": "현재 소속팀", "player_image_url": "페이스온", "model": "모델", "accuracy": "정확도",
    "balanced_accuracy": "균형 정확도", "macro_f1": "Macro-F1", "log_loss": "로그 손실",
    "match_results": "경기 결과", "match_shots_cards": "경기 슈팅·카드", "match_xg": "경기 xG",
    "player_xg_xa_shots": "선수 xG·xA", "player_full_passing": "선수 전체 패스",
    "bayern_matches": "경기수", "players": "출전 선수수", "coverage_note": "제공 범위 설명",
    "player_archive": "1군 선수 아카이브", "coverage": "제공 범위", "source": "출처", "url": "URL",
    "feature_label": "변수", "importance": "중요도",
}

MODEL_LABELS = {
    "Logistic": "로지스틱 회귀",
    "RandomForest": "랜덤 포레스트",
    "HistGradientBoosting": "히스토그램 그래디언트 부스팅",
    "Dummy": "더미 기준선",
}

SOURCE_VALUE_LABELS = {
    "League results 1990/91-1992/93": "리그 경기 결과 1990/91–1992/93",
    "League results and match statistics 1993/94-2025/26": "리그 결과·경기 통계 1993/94–2025/26",
    "Player xG/xA/shots/key passes 2014/15-2025/26": "선수 xG·xA·슈팅·키패스 2014/15–2025/26",
    "Shot events and match xG 2014/15-2021/22": "슈팅 이벤트·경기 xG 2014/15–2021/22",
    "Full player passing 2023/24": "선수 전체 패스 2023/24",
    "Full player passing 2024/25": "선수 전체 패스 2024/25",
    "Current player basics 2025/26": "현재 선수 기본 정보 2025/26",
    "First-team player seasons and all-competition appearances 1990/91-2025/26": "1군 선수 시즌·공식전 출전 1990/91–2025/26",
    "Opponent club crests": "상대 구단 엠블럼",
    "Official club history and imagery": "구단 공식 역사·사진",
}

SOURCE_NAME_LABELS = {
    "AllBundesligaGamesEver (Kicker-derived)": "AllBundesligaGamesEver (Kicker 기반)",
    "Football-Data.co.uk via Datahub": "Football-Data.co.uk · Datahub",
    "Understat aggregated dataset": "Understat 통합 데이터셋",
    "Understat shots dataset": "Understat 슈팅 데이터셋",
    "FBref snapshot via Kaggle": "FBref 스냅샷 · Kaggle",
    "FBref snapshot + Understat": "FBref 스냅샷 + Understat",
    "Transfermarkt public season performance pages": "Transfermarkt 공개 시즌 기록 페이지",
    "OpenLigaDB team metadata": "OpenLigaDB 구단 메타데이터",
    "FC Bayern official history pages": "FC Bayern 공식 역사 페이지",
}

st.set_page_config(page_title="FC Bayern Intelligence", page_icon="🔴", layout="wide", initial_sidebar_state="expanded")


def asset_uri(path: Path) -> str:
    mime = {
        ".svg": "image/svg+xml",
        ".webp": "image/webp",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".otf": "font/otf",
    }.get(path.suffix.lower(), "image/png")
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def css() -> None:
    football_font = asset_uri(ASSETS / "fonts" / "NEXON_Football_Gothic_L.otf")
    st.markdown(
        f"""
        <style>
        @font-face {{
            font-family:"NEXON Football Gothic";
            src:url("{football_font}") format("opentype");
            font-weight:300;
            font-style:normal;
            font-display:swap;
        }}
        :root {{ --red:{RED}; --blue:{BLUE}; --ink:{INK}; --muted:{MUTED}; --panel:rgba(13,18,27,.92); --line:#293446; }}
        html, body, .stApp, .stApp button, .stApp input, .stApp textarea, .stApp select, [class*="css"] {{
            color:var(--ink); font-family:"NEXON Football Gothic","Malgun Gothic",sans-serif !important;
        }}
        p, h1, h2, h3, h4, h5, label, span, div {{ word-break:keep-all; overflow-wrap:break-word; text-wrap:pretty; }}
        .stApp {{
            color:var(--ink);
            background-color:#05080d;
            background-image:linear-gradient(110deg,rgba(3,6,11,.94) 0%,rgba(5,9,16,.86) 48%,rgba(8,11,18,.80) 100%),url("{asset_uri(ASSETS / 'bayern_stadium_dark.webp')}");
            background-size:cover; background-position:center; background-attachment:fixed;
        }}
        [data-testid="stHeader"] {{ background:rgba(5,8,13,.72); backdrop-filter:blur(12px); }}
        .block-container {{ max-width:1480px; padding:1.4rem 2rem 3rem; margin-top:.65rem; margin-bottom:1.2rem; background:rgba(5,9,16,.74); border:1px solid rgba(255,255,255,.07); border-radius:22px; backdrop-filter:blur(9px); box-shadow:0 24px 80px rgba(0,0,0,.38); }}
        [data-testid="stSidebar"] {{ background:linear-gradient(180deg,rgba(10,14,22,.98),rgba(3,5,9,.99)); border-right:1px solid #242d3a; }}
        [data-testid="stSidebar"] * {{ color:#f7f8fa; }}
        [data-testid="stSidebar"] [role="radiogroup"] label {{ padding:.52rem .65rem; border-radius:8px; margin:.12rem 0; }}
        [data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background:rgba(255,255,255,.08); }}
        [data-testid="stSidebar"] [aria-checked="true"] {{ background:rgba(220,5,45,.22); }}
        .side-brand {{ text-align:center; padding:.35rem 0 1.1rem; }}
        .side-brand img {{ width:118px; filter:drop-shadow(0 10px 18px rgba(0,0,0,.38)); }}
        .side-brand h3 {{ color:#fff; margin:.65rem 0 .12rem; font-size:1.1rem; }}
        .side-brand p {{ color:#98a5b6; font-size:.72rem; margin:0; letter-spacing:.08em; }}
        .hero {{ position:relative; overflow:hidden; display:flex; align-items:center; justify-content:space-between; min-height:230px; padding:2.25rem 2.5rem; margin-bottom:1.3rem; border:1px solid rgba(255,255,255,.10); border-radius:20px; background:linear-gradient(118deg,rgba(18,23,34,.96) 0%,rgba(5,8,13,.92) 72%); box-shadow:0 18px 48px rgba(0,0,0,.34); }}
        .hero::before {{ content:""; position:absolute; width:410px; height:410px; right:-160px; top:-245px; border:76px solid rgba(220,5,45,.92); border-radius:50%; }}
        .hero-copy {{ position:relative; z-index:2; max-width:870px; }}
        .hero-logo {{ position:relative; z-index:2; width:155px; margin-left:2rem; filter:drop-shadow(0 14px 24px rgba(0,0,0,.42)); }}
        .eyebrow {{ color:#ff4b68; font-size:.72rem; font-weight:850; letter-spacing:.18em; text-transform:uppercase; }}
        .hero h1 {{ color:#fff; font-size:clamp(2rem,3.15vw,3.45rem); line-height:1.08; margin:.48rem 0 .72rem; letter-spacing:-.035em; white-space:nowrap; }}
        .hero p {{ color:#c8cdd6; max-width:800px; line-height:1.72; margin:0; font-size:1rem; }}
        .metric-card {{ background:linear-gradient(150deg,rgba(22,29,42,.96),rgba(10,14,22,.96)); border:1px solid var(--line); border-top:4px solid var(--red); border-radius:12px; padding:1rem 1.1rem; min-height:112px; box-shadow:0 10px 26px rgba(0,0,0,.22); }}
        .metric-label {{ color:var(--muted); font-size:.72rem; font-weight:800; letter-spacing:.06em; text-transform:uppercase; }}
        .metric-value {{ color:var(--ink); font-size:1.7rem; line-height:1.2; font-weight:850; margin:.32rem 0 .18rem; }}
        .metric-hint {{ color:#8f9bad; font-size:.7rem; }}
        .section {{ color:var(--red); font-weight:850; font-size:.72rem; letter-spacing:.15em; text-transform:uppercase; margin:1.6rem 0 .45rem; }}
        .coverage {{ display:flex; gap:.55rem; align-items:center; background:rgba(15,21,31,.94); border:1px solid var(--line); border-left:4px solid var(--blue); border-radius:10px; padding:.8rem 1rem; margin:.35rem 0 1rem; color:#c7d0dc; }}
        .coverage b {{ color:var(--ink); }}
        .pill {{ display:inline-block; border-radius:999px; padding:.18rem .52rem; font-size:.68rem; font-weight:850; background:rgba(45,143,213,.18); color:#7dc5f7; }}
        .pill.red {{ background:rgba(220,5,45,.18); color:#ff7b93; }}
        .player-profile {{ display:flex; gap:1.2rem; align-items:center; background:linear-gradient(145deg,rgba(20,27,39,.98),rgba(9,13,20,.98)); border:1px solid var(--line); border-left:5px solid var(--red); border-radius:14px; padding:1.25rem 1.35rem; margin:.4rem 0 1rem; box-shadow:0 10px 28px rgba(0,0,0,.25); }}
        .player-avatar {{ position:relative; width:94px; height:108px; flex:0 0 94px; border-radius:18px; overflow:hidden; display:grid; place-items:center; background:radial-gradient(circle at 50% 28%,#283347 0%,#111823 58%,#760019 100%); color:#fff; font-size:1.45rem; font-weight:900; border:2px solid rgba(255,255,255,.16); box-shadow:0 8px 18px rgba(220,5,45,.26); }}
        .player-avatar span {{ position:relative; z-index:1; }}
        .player-avatar img {{ position:absolute; z-index:2; inset:3px; width:calc(100% - 6px); height:calc(100% - 6px); object-fit:contain; object-position:center bottom; background:transparent; border-radius:14px; }}
        .player-name {{ color:var(--ink); font-size:1.42rem; line-height:1.2; font-weight:900; margin-bottom:.28rem; }}
        .player-meta {{ color:var(--muted); font-size:.82rem; line-height:1.55; }}
        .split-strip {{ display:grid; grid-template-columns:repeat(3,1fr); gap:.65rem; margin:.35rem 0 1.1rem; }}
        .split-item {{ background:rgba(15,21,31,.94); border:1px solid var(--line); border-radius:10px; padding:.75rem .9rem; }}
        .split-item b {{ color:var(--ink); font-size:.9rem; }}
        .split-item span {{ display:block; color:var(--muted); font-size:.72rem; margin-top:.18rem; }}
        .model-insight {{ background:linear-gradient(120deg,#111318,#1f242c); color:#eef1f5; border-left:5px solid var(--red); border-radius:12px; padding:1rem 1.15rem; margin:.2rem 0 1rem; line-height:1.6; }}
        .model-insight b {{ color:#fff; }}
        .history-intro {{ display:grid; grid-template-columns:1.45fr 1fr; gap:1rem; margin:.4rem 0 1.2rem; }}
        .history-panel {{ background:linear-gradient(145deg,rgba(20,27,39,.96),rgba(8,12,19,.97)); border:1px solid var(--line); border-radius:16px; padding:1.35rem 1.45rem; line-height:1.75; color:#cbd4df; box-shadow:0 12px 30px rgba(0,0,0,.22); }}
        .history-panel h3 {{ color:#fff; margin:0 0 .6rem; font-size:1.14rem; }}
        .history-panel strong {{ color:#fff; }}
        .identity-quote {{ font-size:1.4rem; font-weight:900; color:#fff; line-height:1.35; margin:.15rem 0 .65rem; }}
        .history-gallery {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:1rem; margin:.5rem 0 1.35rem; }}
        .history-feature {{ overflow:hidden; min-width:0; border:1px solid var(--line); border-radius:17px; background:linear-gradient(145deg,rgba(20,27,39,.98),rgba(7,11,18,.98)); box-shadow:0 14px 32px rgba(0,0,0,.28); }}
        .history-feature-media {{ position:relative; aspect-ratio:16/9; overflow:hidden; background:#111823; }}
        .history-feature-media::after {{ content:""; position:absolute; inset:0; background:linear-gradient(180deg,transparent 52%,rgba(4,7,12,.88)); pointer-events:none; }}
        .history-feature img {{ width:100%; height:100%; object-fit:cover; transition:transform .35s ease; }}
        .history-feature:hover img {{ transform:scale(1.025); }}
        .history-feature-copy {{ padding:1rem 1.1rem 1.15rem; }}
        .history-feature-year {{ color:#ff5470; font-size:.72rem; font-weight:900; letter-spacing:.14em; }}
        .history-feature h3 {{ color:#fff; margin:.35rem 0 .45rem; font-size:1.2rem; line-height:1.35; }}
        .history-feature p {{ color:#aeb9c8; margin:0; font-size:.82rem; line-height:1.65; }}
        .history-feature a {{ display:inline-block; color:#9dd5ff !important; margin-top:.7rem; font-size:.73rem; text-decoration:none; }}
        .history-feature a:hover {{ color:#fff !important; }}
        .timeline-grid {{ display:grid; grid-template-columns:repeat(3,1fr); gap:.75rem; margin:.4rem 0 1.25rem; }}
        .timeline-card {{ position:relative; overflow:hidden; min-height:150px; padding:1.05rem 1.1rem; border-radius:14px; background:linear-gradient(145deg,rgba(21,28,41,.97),rgba(8,12,19,.97)); border:1px solid var(--line); }}
        .timeline-card::after {{ content:""; position:absolute; width:76px; height:76px; right:-28px; bottom:-34px; border:14px solid rgba(220,5,45,.18); border-radius:50%; }}
        .timeline-year {{ color:#ff5b75; font-size:.75rem; font-weight:900; letter-spacing:.08em; }}
        .timeline-title {{ color:#fff; font-size:1rem; font-weight:850; margin:.38rem 0 .35rem; }}
        .timeline-copy {{ color:#aeb9c8; font-size:.78rem; line-height:1.55; }}
        .official-links {{ display:flex; flex-wrap:wrap; gap:.55rem; margin:.45rem 0 1.2rem; }}
        .official-links a {{ color:#dce9f5 !important; text-decoration:none; background:rgba(24,33,47,.95); border:1px solid #354257; border-radius:999px; padding:.45rem .75rem; font-size:.74rem; font-weight:750; }}
        .official-links a:hover {{ color:#fff !important; border-color:var(--red); }}
        .filter-heading {{ display:flex; align-items:center; gap:.65rem; color:#fff; font-size:1rem; font-weight:900; margin-bottom:.2rem; }}
        .filter-heading::before {{ content:""; width:10px; height:10px; border-radius:2px; background:var(--red); box-shadow:16px 0 0 rgba(45,143,213,.85); margin-right:.55rem; }}
        .filter-copy {{ color:#9eabba; font-size:.76rem; line-height:1.55; margin-bottom:.55rem; }}
        [class*="st-key-filter_"] [data-testid="stVerticalBlockBorderWrapper"] {{ background:linear-gradient(125deg,rgba(22,30,44,.98),rgba(11,16,25,.98)); border:1px solid #42516a !important; border-left:5px solid var(--red) !important; border-radius:15px; box-shadow:0 13px 32px rgba(0,0,0,.26); padding:.15rem .35rem; }}
        [class*="st-key-filter_"] [data-baseweb="select"]>div, [class*="st-key-filter_"] [data-baseweb="input"]>div {{ border-color:#596982; box-shadow:0 0 0 1px rgba(255,255,255,.025); }}
        .rival-strip {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:.7rem; margin:.25rem 0 1rem; }}
        .rival-badge {{ display:flex; align-items:center; gap:.75rem; min-height:72px; padding:.7rem .8rem; background:rgba(13,18,27,.95); border:1px solid var(--line); border-radius:12px; }}
        .rival-badge img {{ width:46px; height:46px; object-fit:contain; filter:drop-shadow(0 5px 7px rgba(0,0,0,.4)); }}
        .rival-badge-mark {{ display:grid; place-items:center; width:46px; height:46px; border-radius:50%; background:#273247; color:#fff; font-weight:900; }}
        .rival-badge span {{ color:#f5f7fb; line-height:1.3; font-size:.84rem; }}
        .pitch-note {{ display:flex; justify-content:space-between; gap:1rem; color:#8f9bad; font-size:.72rem; margin:.3rem .2rem .7rem; }}
        [data-testid="stMetric"], [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {{ background:rgba(13,18,27,.94); border:1px solid var(--line); border-radius:13px; box-shadow:0 10px 26px rgba(0,0,0,.20); }}
        [data-testid="stMetric"] {{ padding:.78rem 1rem; }}
        [data-testid="stPlotlyChart"] {{ padding:.25rem .55rem; }}
        [data-testid="stDataFrame"] {{ overflow:hidden; }}
        [data-testid="stMetricLabel"] *, [data-testid="stMetricDelta"] * {{ color:#9facbd !important; }}
        [data-testid="stMetricValue"] {{ color:#f7f9fc; }}
        .stButton>button,.stDownloadButton>button {{ background:#141b27; color:#eef3f8; border:1px solid #37445a; border-radius:8px; font-weight:750; }}
        .stButton>button:hover,.stDownloadButton>button:hover {{ border-color:var(--red); color:var(--red); }}
        div[data-baseweb="select"]>div, div[data-baseweb="input"]>div {{ background:#111823; border-color:#354257; color:#f4f6fa; }}
        [data-baseweb="tab-list"] {{ gap:.35rem; }}
        [data-baseweb="tab"] {{ background:rgba(15,21,31,.88); border-radius:9px 9px 0 0; }}
        [data-testid="stAlert"] {{ background:rgba(15,21,31,.94); border-color:#354257; color:#dbe3ec; }}
        #MainMenu,footer {{ visibility:hidden; }}
        @media(max-width:920px){{.history-intro,.history-gallery{{grid-template-columns:1fr}}.timeline-grid{{grid-template-columns:repeat(2,1fr)}}.hero h1{{white-space:normal}}}}
        @media(max-width:820px){{.block-container{{padding:1rem}}.hero{{padding:1.5rem;min-height:185px}}.hero-logo{{display:none}}.split-strip{{grid-template-columns:1fr}}.timeline-grid{{grid-template-columns:1fr}}.player-profile{{align-items:flex-start}}}}
        </style>
        """,
        unsafe_allow_html=True,
    )


def hero(kicker: str, title: str, description: str) -> None:
    st.markdown(
        f'<div class="hero"><div class="hero-copy"><div class="eyebrow">{kicker}</div><h1>{title}</h1><p>{description}</p></div>'
        f'<img class="hero-logo" src="{asset_uri(ASSETS / "fc_bayern_logo.svg")}" alt="FC Bayern München"></div>',
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, hint: str) -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-hint">{hint}</div></div>',
        unsafe_allow_html=True,
    )


def section(text: str) -> None:
    st.markdown(f'<div class="section">{text}</div>', unsafe_allow_html=True)


def coverage(message: str, available: bool = True) -> None:
    label = '<span class="pill">제공</span>' if available else '<span class="pill red">원자료 없음</span>'
    st.markdown(f'<div class="coverage">{label}<span>{message}</span></div>', unsafe_allow_html=True)


def filter_intro(title: str, description: str) -> None:
    """필터 카드 안에서 조작 위치와 적용 방식을 분명하게 안내합니다."""
    st.markdown(
        f'<div class="filter-heading">{html_lib.escape(title)}</div>'
        f'<div class="filter-copy">{html_lib.escape(description)}</div>',
        unsafe_allow_html=True,
    )


def name_key(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "", text.lower())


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


def archive_key(value: object) -> str:
    key = name_key(value)
    return ADVANCED_NAME_ALIASES.get(key, key)


def position_code(value: object) -> str:
    """서로 다른 공급처의 포지션 표기를 GK/DF/MF/FW 네 그룹으로 정규화합니다."""
    if pd.isna(value):
        return "미제공"
    text = str(value).strip().upper()
    direct = {
        "GOALKEEPER": "GK", "GK": "GK", "G": "GK",
        "DEFENDER": "DF", "DEFENCE": "DF", "DF": "DF", "D": "DF",
        "MIDFIELD": "MF", "MIDFIELDER": "MF", "MF": "MF", "M": "MF",
        "ATTACK": "FW", "ATTACKER": "FW", "FORWARD": "FW", "FW": "FW", "F": "FW", "S": "FW",
    }
    if text in direct:
        return direct[text]
    token = re.split(r"[\s,;/]+", text)[0]
    return direct.get(token, "미제공")


CREST_NAME_ALIASES = {
    "arminiabielefeld": "bielefeld",
    "borussiamgladbach": "borussiamonchengladbach",
    "fortunaduesseldorf": "fortunadusseldorf",
    "greutherfuerth": "greutherfurth",
    "mainz05": "1fsvmainz05",
    "fccologne": "1fckoln",
    "herthaberlin": "herthabsc",
    "nuernberg": "1fcnurnberg",
    "rasenballsportleipzig": "rbleipzig",
}


def crest_for(opponent: object) -> str | None:
    key = CREST_NAME_ALIASES.get(name_key(opponent), name_key(opponent))
    return CREST_BY_KEY.get(key)


def opponent_strip(opponents: list[str]) -> None:
    cards = []
    for opponent in opponents:
        crest = crest_for(opponent)
        initials = "".join(part[0] for part in str(opponent).split()[:2]).upper()
        visual = (
            f'<img src="{html_lib.escape(crest, quote=True)}" alt="{html_lib.escape(opponent, quote=True)}" '
            'onerror="this.style.display=\'none\'">'
            if crest else f'<div class="rival-badge-mark">{html_lib.escape(initials)}</div>'
        )
        cards.append(f'<div class="rival-badge">{visual}<span>{html_lib.escape(opponent)}</span></div>')
    st.markdown(f'<div class="rival-strip">{"".join(cards)}</div>', unsafe_allow_html=True)


def korean_table(frame: pd.DataFrame) -> pd.DataFrame:
    """사용자에게 표시하거나 내려받는 표의 컬럼명과 공통 값을 한국어로 통일합니다."""
    translated = frame.copy()
    if "match_date" in translated.columns:
        dates = pd.to_datetime(translated["match_date"], errors="coerce")
        translated["match_date"] = dates.dt.strftime("%Y-%m-%d")
    for col in ("first_meeting", "latest_meeting", "date_of_birth"):
        if col in translated.columns:
            dates = pd.to_datetime(translated[col], errors="coerce")
            translated[col] = dates.dt.strftime("%Y-%m-%d")
    if "venue" in translated.columns:
        translated["venue"] = translated["venue"].replace({"Home": "홈", "Away": "원정"})
    if "result" in translated.columns:
        translated["result"] = translated["result"].replace({"Win": "승", "Draw": "무", "Loss": "패"})
    if "foot" in translated.columns:
        translated["foot"] = translated["foot"].replace({"right": "오른발", "left": "왼발", "both": "양발"})
    for col in ("position", "primary_position", "position_group"):
        if col in translated.columns:
            translated[col] = translated[col].map(position_code)
    if "model" in translated.columns:
        translated["model"] = translated["model"].replace(MODEL_LABELS)
    if "coverage" in translated.columns:
        translated["coverage"] = translated["coverage"].replace(SOURCE_VALUE_LABELS)
    if "source" in translated.columns:
        translated["source"] = translated["source"].replace(SOURCE_NAME_LABELS)
    if "coverage_note" in translated.columns:
        translated["coverage_note"] = translated["coverage_note"].astype(str).str.replace(
            "선수 명단·출전 + 선수 명단·출전", "선수 명단·출전", regex=False
        )
    return translated.rename(columns=KO_COLUMNS)


def chart(fig: go.Figure, height: int = 430) -> None:
    fig.update_layout(
        height=height, margin=dict(l=18, r=18, t=62, b=24), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK, family="NEXON Football Gothic, Malgun Gothic, sans-serif"), title_font=dict(size=18, color=INK), title_x=.02,
        hoverlabel=dict(bgcolor="#0b1018", font_color="#fff", bordercolor="#3b4657"), legend_title_text="",
        colorway=[RED, BLUE, "#9aa7b9", "#f5a623", "#2eaa74"],
    )
    fig.update_xaxes(gridcolor=GRID, linecolor="#3a4658", tickfont=dict(color=MUTED), title_font=dict(color=MUTED), zerolinecolor="#3a4658")
    fig.update_yaxes(gridcolor=GRID, linecolor="#3a4658", tickfont=dict(color=MUTED), title_font=dict(color=MUTED), zerolinecolor="#3a4658")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


@st.cache_data(show_spinner=False)
def load() -> tuple[pd.DataFrame, ...]:
    matches = pd.read_csv(DATA / "01_bayern_matches_1990_2026.csv", parse_dates=["match_date"])
    seasons = pd.read_csv(DATA / "02_bayern_season_summary.csv")
    rivals = pd.read_csv(DATA / "03_bayern_rival_summary.csv", parse_dates=["first_meeting", "latest_meeting"])
    players = pd.read_csv(DATA / "04_bayern_player_seasons_2014_2026.csv")
    shots = pd.read_csv(DATA / "06_bayern_shot_events_2014_2022.csv", parse_dates=["match_date"])
    available = pd.read_csv(DATA / "07_data_availability_by_season.csv")
    sources = pd.read_csv(DATA / "08_source_manifest.csv")
    player_history = pd.read_csv(DATA / "11_bayern_player_season_history_1990_2026.csv")
    player_archive = pd.read_csv(DATA / "12_bayern_player_archive_1990_2026.csv")
    crests = pd.read_csv(DATA / "13_opponent_crest_urls.csv")
    players["position_group"] = players["primary_position"].map(position_code)
    return matches, seasons, rivals, players, shots, available, sources, player_history, player_archive, crests


css()
matches, seasons, rivals, players, shots, available, sources, player_history, player_archive, crests = load()
CREST_BY_KEY = {
    CREST_NAME_ALIASES.get(name_key(row.opponent), name_key(row.opponent)): row.crest_url
    for row in crests.itertuples()
    if pd.notna(row.crest_url) and str(row.crest_url).startswith("http")
}

PAGES = ["홈", "역사·시대 분석", "시즌 기록 검색", "라이벌 분석", "선수 아카이브", "선수 고급 기록", "패스 랩", "xG·슈팅 맵", "AI 모델", "데이터 제공 범위"]
with st.sidebar:
    st.markdown(
        f'<div class="side-brand"><img src="{asset_uri(ASSETS / "fc_bayern_logo.svg")}"><h3>FC Bayern Intelligence</h3><p>MIA SAN MIA · 1990–2026</p></div>',
        unsafe_allow_html=True,
    )
    page = st.radio("메뉴", PAGES, label_visibility="collapsed")
    st.divider()
    st.image(str(ASSETS / "bundesliga_logo.svg"), width="stretch")
    st.caption("Bundesliga 데이터 · 독립 포트폴리오 프로젝트")
    st.write(f"**{matches.season.nunique()}**개 시즌")
    st.write(f"**{len(matches):,}**경기")
    st.write(f"**{len(player_archive):,}**명 1군 출전 선수")
    st.write(f"**{len(player_history):,}**건 선수-시즌")


if page == "홈":
    hero(
        "SEIT 1900 · MÜNCHEN",
        "FC Bayern München",
        "뮌헨의 작은 축구 모임에서 출발해 독일의 기록 챔피언이 된 구단. 125년의 역사와 ‘Mia San Mia’의 정체성을 데이터로 이어 봅니다.",
    )

    section("바이에른 뮌헨은 어떤 팀인가")
    st.markdown(
        """
        <div class="history-intro">
          <div class="history-panel">
            <h3>뮌헨에서 시작된 독일 축구의 기준</h3>
            <strong>FC 바이에른 뮌헨</strong>은 1900년 2월 27일 뮌헨 슈바빙에서 창단했습니다. 1932년 첫 독일 챔피언에 올랐고, 1965년 분데스리가 승격 뒤 국내 기록 챔피언이자 유럽 축구의 중심으로 성장했습니다.
          </div>
          <div class="history-panel">
            <div class="identity-quote">“Mia San Mia” — 우리는 우리다.</div>
            자신감, 책임, 결속, 역경을 이겨내는 태도를 뜻합니다. 선수·팬·도시가 하나로 움직이는 바이에른의 문화를 가장 짧고 강하게 표현한 문장입니다.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section("공식 사진으로 보는 결정적 장면")
    st.markdown(
        """
        <div class="history-gallery">
          <article class="history-feature">
            <div class="history-feature-media"><img loading="lazy" src="https://img.fcbayern.com/image/upload/f_auto/q_auto/ar_16%3A9%2Cc_fill%2Cg_custom%2Cw_1024/v1740483205/cms/public/images/fcbayern-com/homepage/sonstiges/122%20Geburtstag%20FC%20Bayern%20M%C3%BCnchen/Epoche%201/02_1900_Gr%C3%BCndungsurkunde.jpg" alt="1900년 FC 바이에른 창립 문서" onerror="this.closest('.history-feature-media').style.display='none'"></div>
            <div class="history-feature-copy"><div class="history-feature-year">1900 · FOUNDATION</div><h3>11명이 시작한 뮌헨의 클럽</h3><p>프란츠 욘을 포함한 창립 멤버들이 카페 기젤라에서 새 축구 클럽의 출발을 선언했습니다.</p><a href="https://fcbayern.com/en/club/history/mile-stones/milestones-in-bayern-s-history" target="_blank">사진·기록: FC Bayern 공식 역사 ↗</a></div>
          </article>
          <article class="history-feature">
            <div class="history-feature-media"><img loading="lazy" src="https://img.fcbayern.com/image/upload/f_auto/q_auto/ar_16%3A9%2Cc_fill%2Cg_custom%2Cw_1024/v1740485749/cms/public/images/fcbayern-com/homepage/club/erfolge/champions-league/1974_header.jpg" alt="1974년 유러피언컵 우승" onerror="this.closest('.history-feature-media').style.display='none'"></div>
            <div class="history-feature-copy"><div class="history-feature-year">1974–1976 · EUROPE</div><h3>유러피언컵 3연패</h3><p>베켄바워·게르트 뮐러·마이어 세대가 유럽 최고 대회를 세 시즌 연속 제패했습니다.</p><a href="https://fcbayern.com/en/club/history/mile-stones/milestones-in-bayern-s-history" target="_blank">사진·기록: FC Bayern 공식 역사 ↗</a></div>
          </article>
          <article class="history-feature">
            <div class="history-feature-media"><img loading="lazy" src="https://img.fcbayern.com/image/upload/f_auto/q_auto/ar_16%3A9%2Cc_fill%2Cg_custom%2Cw_1024/v1740492863/cms/public/images/fcbayern-com/homepage/saison-19-20/120-jahre/triple_get_020613.jpg" alt="2013년 트레블" onerror="this.closest('.history-feature-media').style.display='none'"></div>
            <div class="history-feature-copy"><div class="history-feature-year">2013 · TREBLE</div><h3>독일 구단 최초의 트레블</h3><p>분데스리가·DFB-포칼·챔피언스리그를 한 시즌에 모두 차지하며 새 기준을 세웠습니다.</p><a href="https://fcbayern.com/en/club/history/mile-stones/milestones-in-bayern-s-history" target="_blank">사진·기록: FC Bayern 공식 역사 ↗</a></div>
          </article>
          <article class="history-feature">
            <div class="history-feature-media"><img loading="lazy" src="https://img.fcbayern.com/image/upload/f_auto/q_auto/ar_2%3A1%2Cc_fill%2Cg_custom%2Cw_1280/v1601372223/cms/public/images/fcbayern-com/media/images/homepage/stadien/allianz-arena/arena_ima_111205.jpg" alt="알리안츠 아레나" onerror="this.closest('.history-feature-media').style.display='none'"></div>
            <div class="history-feature-copy"><div class="history-feature-year">2005–NOW · HOME</div><h3>알리안츠 아레나 시대</h3><p>붉게 빛나는 다이아몬드 외피의 홈구장은 경기 경험과 글로벌 브랜드를 상징합니다.</p><a href="https://fcbayern.com/en/club/allianz-arena" target="_blank">사진·정보: FC Bayern 공식 아레나 ↗</a></div>
          </article>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section("125년 핵심 연표")
    milestones = [
        ("1932", "첫 독일 챔피언", "결승에서 아인트라흐트 프랑크푸르트를 2-0으로 꺾고 처음 독일 정상에 올랐습니다."),
        ("1957", "첫 DFB-포칼", "포르투나 뒤셀도르프를 상대로 구단 역사상 첫 독일 컵 우승을 차지했습니다."),
        ("1965", "분데스리가 승격", "리기오날리가 남부 우승과 승격 플레이오프를 거쳐 전국 1부 무대에 합류했습니다."),
        ("1967–1969", "유럽 첫 우승과 첫 더블", "1967년 컵위너스컵으로 유럽 첫 트로피를 들었고, 1969년 리그·컵 더블을 달성했습니다."),
        ("1987", "독일 기록 챔피언", "열 번째 독일 챔피언십을 획득하며 뉘른베르크를 넘어 최다 우승 구단이 됐습니다."),
        ("1996", "UEFA컵 우승", "보르도를 꺾고 당시 유럽 3대 클럽 대회를 모두 우승한 세 번째 구단이 됐습니다."),
        ("2001", "유럽 정상 복귀", "발렌시아와의 승부차기 끝에 25년 만에 챔피언스리그 정상으로 돌아왔습니다."),
        ("2020–2021", "한 해 6관왕", "두 번째 트레블에 UEFA 슈퍼컵·독일 슈퍼컵·클럽 월드컵을 더해 6개 트로피를 석권했습니다."),
        ("2025", "창단 125주년", "세대를 잇는 역사와 ‘Mia San Mia’의 정체성을 기념하며 다음 시대를 선언했습니다."),
    ]
    timeline_html = "".join(
        f'<div class="timeline-card"><div class="timeline-year">{year}</div>'
        f'<div class="timeline-title">{title}</div><div class="timeline-copy">{copy}</div></div>'
        for year, title, copy in milestones
    )
    st.markdown(f'<div class="timeline-grid">{timeline_html}</div>', unsafe_allow_html=True)

    section("더 깊이 읽기")
    st.markdown(
        """
        <div class="official-links">
          <a href="https://fcbayern.com/en/club/history/mile-stones/milestones-in-bayern-s-history" target="_blank">구단 공식 핵심 역사 ↗</a>
          <a href="https://fcbayern.com/en/club/history/mile-stones" target="_blank">시대별 공식 역사 ↗</a>
          <a href="https://fcbayern.com/en/club/allianz-arena" target="_blank">알리안츠 아레나 공식 안내 ↗</a>
          <a href="https://fcbayern.com/en/news/2025/02/fc-bayerns-125th-anniversary-jersey-creating-originals-since-1900" target="_blank">125주년과 Mia San Mia ↗</a>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section("데이터로 보는 1990년 이후")
    cols = st.columns(5)
    with cols[0]: metric_card("분석 시즌", f"{seasons.season.nunique()}개", "1990/91–2025/26")
    with cols[1]: metric_card("리그 경기", f"{len(matches):,}", "바이에른 경기만 정규화")
    with cols[2]: metric_card("1군 출전 선수", f"{len(player_archive):,}명", "공식전 1경기 이상")
    with cols[3]: metric_card("리그 우승", f"{int(seasons.champion.sum())}회", "분석 기간 기준")
    with cols[4]: metric_card("총 득점", f"{int(matches.goals_for.sum()):,}", f"경기당 {matches.goals_for.mean():.2f}골")

    left, right = st.columns([1.6, 1])
    with left:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=seasons.season, y=seasons.points_per_game, mode="lines+markers", name="경기당 승점", line=dict(color=RED, width=3.5), marker=dict(size=6), fill="tozeroy", fillcolor="rgba(220,5,45,.08)"))
        fig.update_layout(title="시즌별 경기당 승점")
        fig.update_xaxes(nticks=13, tickangle=-45)
        fig.update_yaxes(range=[0, 3.08], title="PPG")
        chart(fig)
    with right:
        decades = seasons.assign(decade=(seasons.season_start // 10 * 10).astype(str) + "s").groupby("decade", as_index=False).agg(titles=("champion", "sum"), avg_rank=("rank", "mean"))
        fig = px.bar(decades, x="decade", y="titles", text="titles", title="시대별 리그 우승", color_discrete_sequence=[RED])
        fig.update_traces(textposition="outside")
        fig.update_yaxes(dtick=1, title="우승")
        chart(fig)

    coverage("1군 출전 선수는 전 시즌 제공 · 선수 xG·xA는 2014/15부터 · 전체 패스는 2023/24~2024/25 제공")
    section("최신 시즌")
    latest = seasons.iloc[-1]
    c = st.columns(5)
    c[0].metric("시즌", latest.season)
    c[1].metric("최종 순위", f"{int(latest['rank'])}위")
    c[2].metric("승-무-패", f"{int(latest.wins)}-{int(latest.draws)}-{int(latest.losses)}")
    c[3].metric("득실차", f"{int(latest.goal_difference):+d}")
    c[4].metric("승점(3점제)", int(latest.points_3pt_basis))


elif page == "역사·시대 분석":
    hero("ERA EXPLORER", "역사·시대 분석", "1990년대부터 현재까지 순위, 승률, 득점력과 우승 흐름이 어떻게 바뀌었는지 비교합니다.")
    min_year, max_year = int(seasons.season_start.min()), int(seasons.season_start.max())
    with st.container(border=True, key="filter_history"):
        filter_intro("분석 기간 선택", "슬라이더의 양끝을 드래그하면 선택 구간의 KPI와 모든 그래프가 동시에 바뀝니다.")
        years = st.slider("분석 구간", min_year, max_year, (min_year, max_year))
        st.caption("사용법 · 왼쪽 핸들은 시작연도, 오른쪽 핸들은 종료연도입니다. 한 시대만 좁혀 비교할 수 있습니다.")
    view = seasons[seasons.season_start.between(*years)].copy()
    c = st.columns(4)
    c[0].metric("우승", f"{int(view.champion.sum())}회")
    c[1].metric("평균 순위", f"{view['rank'].mean():.2f}위")
    c[2].metric("평균 승률", f"{(view.wins/view.matches).mean()*100:.1f}%")
    c[3].metric("경기당 득점", f"{(view.goals_for/view.matches).mean():.2f}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=view.season, y=view["rank"], mode="lines+markers", name="최종 순위", line=dict(color=BLUE, width=3), marker=dict(size=7)))
    champions = view[view.champion]
    fig.add_trace(go.Scatter(x=champions.season, y=champions["rank"], mode="markers", name="우승", marker=dict(color=RED, size=14, symbol="star")))
    fig.update_layout(title="시즌 최종 순위와 우승")
    fig.update_yaxes(autorange="reversed", dtick=1, title="순위")
    fig.update_xaxes(tickangle=-45, nticks=18)
    chart(fig, 480)

    long = view.melt(id_vars="season", value_vars=["goals_for", "goals_against"], var_name="metric", value_name="goals")
    long["metric"] = long.metric.map({"goals_for":"득점", "goals_against":"실점"})
    fig = px.line(long, x="season", y="goals", color="metric", markers=True, title="득점·실점 추세", color_discrete_map={"득점":RED, "실점":"#7b8493"})
    fig.update_xaxes(tickangle=-45, nticks=18)
    chart(fig)


elif page == "시즌 기록 검색":
    hero("SEASON RECORDS", "시즌 기록 검색", "시즌을 선택하면 경기 결과와 해당 시즌에 실제로 제공되는 상세 지표만 표시합니다.")
    with st.container(border=True, key="filter_season"):
        filter_intro("시즌 선택", "선택 상자를 누르면 검색할 시즌을 바꿀 수 있습니다. 아래 KPI·차트·경기표가 모두 같은 시즌으로 갱신됩니다.")
        season = st.selectbox("시즌", seasons.season.sort_values(ascending=False).tolist())
        st.caption("필터 설명 · 오래된 시즌은 결과 중심, 최근 시즌은 슈팅·카드·xG 등 공개 원자료가 있는 항목까지 표시합니다.")
    summary = seasons[seasons.season.eq(season)].iloc[0]
    games = matches[matches.season.eq(season)].sort_values("match_date")
    av = available[available.season.eq(season)].iloc[0]
    c = st.columns(5)
    c[0].metric("최종 순위", f"{int(summary['rank'])}위")
    c[1].metric("승-무-패", f"{int(summary.wins)}-{int(summary.draws)}-{int(summary.losses)}")
    c[2].metric("득점", int(summary.goals_for))
    c[3].metric("실점", int(summary.goals_against))
    c[4].metric("승점", int(summary.points_3pt_basis), "전 시즌 3점제 환산")

    details = []
    if av.match_shots_cards: details.append("슈팅·유효슈팅·코너·카드")
    if av.match_xg: details.append("경기 xG")
    if av.player_xg_xa_shots: details.append("선수 xG·xA·키패스")
    if av.player_full_passing: details.append("선수 전체 패스")
    coverage(f"{season}: 경기 결과 제공" + (" · " + " · ".join(details) if details else " · 추가 상세 지표 원자료 없음"), bool(details))

    left, right = st.columns([1.4, 1])
    with left:
        cumulative = games.copy()
        cumulative["cumulative_points"] = cumulative.points.cumsum()
        fig = px.line(cumulative, x="bayern_match_number", y="cumulative_points", markers=True, title="경기별 누적 승점", color_discrete_sequence=[RED])
        fig.update_traces(line_width=3)
        fig.update_xaxes(title="시즌 경기 번호")
        fig.update_yaxes(title="누적 승점")
        chart(fig)
    with right:
        mix = games.result.value_counts().rename_axis("result").reset_index(name="games")
        mix["result"] = mix.result.map({"Win":"승", "Draw":"무", "Loss":"패"})
        fig = px.pie(mix, names="result", values="games", hole=.66, title="결과 구성", color="result", color_discrete_map={"승":RED,"무":"#98a2b3","패":"#101828"})
        fig.update_traces(textinfo="percent+label", marker=dict(line=dict(color="#0b1018", width=3)))
        fig.update_layout(showlegend=False)
        chart(fig)

    if av.match_shots_cards:
        section("경기 상세 기록")
        detail_cols = ["match_date","venue","opponent","goals_for","goals_against","shots_for","shots_against","shots_on_target_for","shots_on_target_against","corners_for","yellow_for"]
    else:
        section("경기 기록")
        detail_cols = ["match_date","venue","opponent","goals_for","goals_against","result"]
    log = games[detail_cols].copy()
    log.insert(2, "opponent_crest", log["opponent"].map(crest_for))
    st.dataframe(
        korean_table(log),
        hide_index=True,
        width="stretch",
        height=520,
        column_config={"구단 마크": st.column_config.ImageColumn("구단 마크", width="small")},
    )
    st.download_button("선택 시즌 CSV 다운로드", korean_table(games).to_csv(index=False).encode("utf-8-sig"), f"bayern_{season.replace('/','_')}.csv", "text/csv")


elif page == "라이벌 분석":
    hero("RIVALRY ROOM", "상대 전적 분석", "도르트문트부터 레버쿠젠까지, 1990/91 이후 맞대결의 결과와 득점 우위를 비교합니다.")
    defaults = [x for x in ["Borussia Dortmund", "Bayer Leverkusen", "Borussia Mönchengladbach"] if x in rivals.opponent.values]
    with st.container(border=True, key="filter_rivals"):
        filter_intro("비교할 라이벌 선택", "선택 상자를 눌러 최대 5팀까지 고르면 결과 구성·승률·득실차를 같은 기준으로 비교합니다.")
        opponents = st.multiselect("비교 상대 (최대 5팀)", rivals.opponent.tolist(), default=defaults, max_selections=5)
        st.caption("필터 설명 · 선택한 팀은 × 버튼으로 제거할 수 있고, 빈 영역을 다시 누르면 다른 팀을 추가할 수 있습니다.")
    if not opponents:
        st.info("상대를 한 팀 이상 선택하세요.")
        st.stop()
    opponent_strip(opponents)
    rv = rivals[rivals.opponent.isin(opponents)].copy()
    rival_long = rv.melt(id_vars="opponent", value_vars=["wins", "draws", "losses"], var_name="result_type", value_name="games_count")
    rival_long["result_type"] = rival_long.result_type.map({"wins": "승", "draws": "무", "losses": "패"})
    fig = px.bar(
        rival_long, x="opponent", y="games_count", color="result_type", barmode="stack",
        title="맞대결 결과 구성", labels={"opponent": "상대팀", "games_count": "경기수", "result_type": "결과"},
        color_discrete_map={"승": RED, "무": "#98a2b3", "패": "#101828"},
    )
    fig.update_layout(legend=dict(orientation="h", y=1.12))
    fig.update_yaxes(title="경기")
    chart(fig)
    fig = px.scatter(rv, x="win_rate", y="goal_difference", size="games", color="opponent", text="opponent", title="승률과 득실 우위", size_max=45)
    fig.update_traces(textposition="top center")
    fig.update_xaxes(ticksuffix="%", title="바이에른 승률")
    fig.update_yaxes(title="누적 득실차")
    chart(fig)
    section("상대 전적 상세")
    rival_table = rv[["opponent","games","wins","draws","losses","goals_for","goals_against","win_rate","first_meeting","latest_meeting"]].round(1)
    rival_table.insert(0, "opponent_crest", rival_table["opponent"].map(crest_for))
    st.dataframe(
        korean_table(rival_table),
        hide_index=True,
        width="stretch",
        column_config={"구단 마크": st.column_config.ImageColumn("구단 마크", width="small")},
    )


elif page == "선수 아카이브":
    hero(
        "FIRST-TEAM ARCHIVE",
        "바이에른을 거쳐간 모든 선수",
        "1990/91~2025/26 남자 1군 공식전에서 실제로 출전한 선수 전원을 시즌 경력과 함께 검색합니다. 등록만 되고 출전하지 않은 선수는 포함하지 않습니다.",
    )
    coverage(
        f"총 {len(player_archive):,}명 · 페이스온 {player_archive.player_image_url.notna().sum():,}명 · "
        f"{len(player_history):,}개 선수-시즌 · 출전·득점·도움은 모든 공식대회 합계 · 고급지표는 제공 시즌만 연결"
    )

    archive_tab, squad_tab, leaders_tab = st.tabs(["전체 선수 검색", "시즌별 출전 선수", "역대 리더보드"])

    with archive_tab:
        section("선수 찾기")
        with st.container(border=True, key="filter_archive"):
            filter_intro("선수 검색 필터", "이름·포지션·활동연도를 함께 적용합니다. 입력하거나 선택하는 즉시 선수표와 상세 선택 목록이 갱신됩니다.")
            f1, f2, f3 = st.columns([1.35, 1, 1.45])
            with f1:
                query = st.text_input("선수 이름 검색", placeholder="예: Müller, Robben, Kane")
            with f2:
                pos_labels = {"GK": "골키퍼", "DF": "수비수", "MF": "미드필더", "FW": "공격수"}
                selected_positions = st.multiselect(
                    "포지션",
                    ["GK", "DF", "MF", "FW"],
                    default=["GK", "DF", "MF", "FW"],
                    format_func=lambda value: f"{value} · {pos_labels[value]}",
                )
            with f3:
                season_window = st.slider(
                    "바이에른 활동 시즌",
                    int(player_archive.first_season_start.min()),
                    int(player_archive.last_season_start.max()),
                    (int(player_archive.first_season_start.min()), int(player_archive.last_season_start.max())),
                )
            st.caption("필터 설명 · 활동연도 범위와 한 시즌이라도 겹치는 선수를 포함합니다. 모든 포지션을 해제하면 결과가 비어 있습니다.")

        filtered = player_archive[
            player_archive.position_group.isin(selected_positions)
            & player_archive.first_season_start.le(season_window[1])
            & player_archive.last_season_start.ge(season_window[0])
        ].copy()
        if query.strip():
            filtered = filtered[filtered.player.str.contains(re.escape(query.strip()), case=False, na=False)]

        c = st.columns(4)
        c[0].metric("검색 선수", f"{len(filtered):,}명")
        c[1].metric("국적", f"{filtered.nationality.nunique():,}개")
        c[2].metric("누적 공식전", f"{int(filtered.appearances.sum()):,}경기")
        c[3].metric("고급지표 연결", f"{int(filtered.has_advanced_data.sum()):,}명")

        if filtered.empty:
            st.info("조건에 맞는 선수가 없습니다. 검색어나 시즌 범위를 변경하세요.")
        else:
            archive_table = filtered[[
                "player_image_url", "player", "position_group", "nationality", "first_season", "last_season",
                "seasons", "appearances", "goals", "assists", "minutes", "has_advanced_data",
            ]].rename(columns={
                "player_image_url": "페이스온", "player": "선수", "position_group": "포지션", "nationality": "국적",
                "first_season": "첫 시즌", "last_season": "마지막 시즌", "seasons": "시즌 수",
                "appearances": "공식전", "goals": "득점", "assists": "도움", "minutes": "출전시간",
                "has_advanced_data": "고급지표",
            })
            archive_table["페이스온"] = archive_table["페이스온"].where(archive_table["페이스온"].notna(), None)
            st.dataframe(
                archive_table,
                hide_index=True,
                width="stretch",
                height=470,
                column_config={
                    "페이스온": st.column_config.ImageColumn("페이스온", width="small"),
                    "공식전": st.column_config.NumberColumn(format="%,d"),
                    "득점": st.column_config.NumberColumn(format="%,d"),
                    "도움": st.column_config.NumberColumn(format="%,d"),
                    "출전시간": st.column_config.NumberColumn(format="%,d분"),
                    "고급지표": st.column_config.CheckboxColumn(),
                },
            )
            st.download_button(
                "검색 결과 CSV 다운로드",
                korean_table(filtered).to_csv(index=False).encode("utf-8-sig"),
                "bayern_all_players_filtered.csv",
                "text/csv",
            )

            section("선수 상세 프로필")
            options = filtered.sort_values(["appearances", "player"], ascending=[False, True])
            selected_id = st.selectbox(
                "선수 상세",
                options.player_id.astype(int).tolist(),
                format_func=lambda player_id: options.loc[options.player_id.eq(player_id), "player"].iloc[0],
            )
            profile = player_archive[player_archive.player_id.eq(selected_id)].iloc[0]
            career = player_history[player_history.player_id.eq(selected_id)].sort_values("season_start")
            initials = "".join(part[0] for part in str(profile.player).split()[:2]).upper()
            dob = str(profile.date_of_birth) if pd.notna(profile.date_of_birth) else "미제공"
            foot = str(profile.foot) if pd.notna(profile.foot) and str(profile.foot) != "N/A" else "미제공"
            foot = {"right": "오른발", "left": "왼발", "both": "양발"}.get(foot, foot)
            face_url = str(profile.player_image_url) if pd.notna(profile.player_image_url) else ""
            face_img = (
                f'<img src="{html_lib.escape(face_url, quote=True)}" alt="{html_lib.escape(str(profile.player), quote=True)}" '
                'onerror="this.style.display=\'none\'">'
                if face_url.startswith("http") else ""
            )
            st.markdown(
                f'<div class="player-profile"><div class="player-avatar"><span>{html_lib.escape(initials)}</span>{face_img}</div>'
                f'<div><div class="player-name">{html_lib.escape(str(profile.player))}</div>'
                f'<div class="player-meta">{html_lib.escape(position_code(profile.position_group))} · {html_lib.escape(str(profile.nationality))}<br>'
                f'생년월일 {html_lib.escape(dob)} · 주발 {html_lib.escape(foot)} · '
                f'{profile.first_season}~{profile.last_season}</div></div></div>',
                unsafe_allow_html=True,
            )

            pc = st.columns(6)
            pc[0].metric("시즌", f"{int(profile.seasons)}개")
            pc[1].metric("공식전", f"{int(profile.appearances):,}")
            pc[2].metric("득점", f"{int(profile.goals):,}")
            pc[3].metric("도움", f"{int(profile.assists):,}")
            pc[4].metric("출전시간", f"{int(profile.minutes):,}분")
            pc[5].metric("경기당 공격P", f"{(profile.goals + profile.assists) / profile.appearances:.2f}")

            left, right = st.columns([1.45, 1])
            with left:
                fig = px.bar(
                    career,
                    x="season",
                    y="appearances",
                    text="appearances",
                    title=f"{profile.player} 시즌별 공식전 출전",
                    color_discrete_sequence=[RED],
                )
                fig.update_traces(textposition="outside")
                fig.update_xaxes(tickangle=-45, title="")
                fig.update_yaxes(title="경기")
                chart(fig, 450)
            with right:
                contribution = career.melt(
                    id_vars="season",
                    value_vars=["goals", "assists"],
                    var_name="metric",
                    value_name="value",
                )
                contribution["metric"] = contribution.metric.map({"goals": "득점", "assists": "도움"})
                fig = px.bar(
                    contribution,
                    x="season",
                    y="value",
                    color="metric",
                    barmode="group",
                    title="시즌별 득점·도움",
                    color_discrete_map={"득점": RED, "도움": BLUE},
                )
                fig.update_xaxes(tickangle=-45, title="")
                fig.update_yaxes(title="공격포인트")
                chart(fig, 450)

            advanced = players.copy()
            advanced["archive_key"] = advanced.player.map(archive_key)
            player_advanced = advanced[advanced.archive_key.eq(archive_key(profile.player)) & advanced.games.gt(0)]
            if player_advanced.has_advanced_attack.any():
                coverage(
                    f"{profile.player}: "
                    f"{player_advanced.loc[player_advanced.has_advanced_attack, 'season'].min()}부터 공개된 xG·xA 자료 연결"
                )
                advanced_table = player_advanced.sort_values("season_start")[[
                    "season", "games", "minutes", "goals", "assists", "shots", "xg", "xa", "key_passes",
                ]].rename(columns={
                    "season": "시즌", "games": "경기", "minutes": "출전시간", "goals": "득점",
                    "assists": "도움", "shots": "슈팅", "xg": "xG", "xa": "xA", "key_passes": "키패스",
                })
                st.dataframe(advanced_table.round(2), hide_index=True, width="stretch")
            else:
                coverage(
                    f"{profile.player}: 해당 활동 시기에는 공개 xG·xA 원자료가 없어 기본 공식전 기록만 제공합니다.",
                    False,
                )

    with squad_tab:
        with st.container(border=True, key="filter_squad"):
            filter_intro("출전 선수 시즌 선택", "시즌을 누르면 그 기간 남자 1군 공식전에 실제 출전한 선수만 불러옵니다.")
            season = st.selectbox("시즌 선택", sorted(player_history.season.unique(), reverse=True), key="archive_squad_season")
            st.caption("필터 설명 · 등록만 되고 출전하지 않은 선수는 제외하며, 출전·득점·도움은 모든 공식대회 합계입니다.")
        squad = player_history[player_history.season.eq(season)].merge(
            player_archive[["player_id", "player_image_url"]], on="player_id", how="left"
        ).sort_values(
            ["appearances", "minutes"], ascending=False
        )
        c = st.columns(4)
        c[0].metric("출전 선수", f"{squad.player_id.nunique()}명")
        c[1].metric("공식전 출전 합계", f"{int(squad.appearances.sum()):,}")
        c[2].metric("득점 합계", f"{int(squad.goals.sum()):,}")
        c[3].metric("도움 합계", f"{int(squad.assists.sum()):,}")
        coverage(f"{season}: 한 경기라도 출전한 선수만 표시 · 모든 공식대회 합계")
        squad_table = squad[[
            "player_image_url", "player", "position_group", "nationality", "age", "appearances", "goals", "assists",
            "minutes", "squad_selections", "yellow_cards", "red_cards",
        ]].rename(columns={
            "player_image_url": "페이스온", "player": "선수", "position_group": "포지션", "nationality": "국적", "age": "나이",
            "appearances": "공식전", "goals": "득점", "assists": "도움", "minutes": "출전시간",
            "squad_selections": "명단 포함", "yellow_cards": "경고", "red_cards": "퇴장",
        })
        squad_table["페이스온"] = squad_table["페이스온"].where(squad_table["페이스온"].notna(), None)
        st.dataframe(
            squad_table,
            hide_index=True,
            width="stretch",
            height=650,
            column_config={"페이스온": st.column_config.ImageColumn("페이스온", width="small")},
        )
        st.download_button(
            "이 시즌 선수 기록 다운로드",
            korean_table(squad).to_csv(index=False).encode("utf-8-sig"),
            f"bayern_players_{season.replace('/', '_')}.csv",
            "text/csv",
        )

    with leaders_tab:
        left, right = st.columns(2)
        with left:
            leaders = player_archive.nlargest(15, "appearances").sort_values("appearances")
            fig = px.bar(
                leaders,
                x="appearances",
                y="player",
                orientation="h",
                text="appearances",
                title="공식전 최다 출전 TOP 15",
                color_discrete_sequence=[BLUE],
            )
            fig.update_traces(textposition="outside")
            fig.update_xaxes(title="경기")
            fig.update_yaxes(title="")
            chart(fig, 610)
        with right:
            scorers = player_archive.nlargest(15, "goals").sort_values("goals")
            fig = px.bar(
                scorers,
                x="goals",
                y="player",
                orientation="h",
                text="goals",
                title="공식전 최다 득점 TOP 15",
                color_discrete_sequence=[RED],
            )
            fig.update_traces(textposition="outside")
            fig.update_xaxes(title="득점")
            fig.update_yaxes(title="")
            chart(fig, 610)
        st.caption("순위는 1990/91~2025/26 분석 구간 내 바이에른 남자 1군 공식대회 합계입니다.")


elif page == "선수 고급 기록":
    hero("PLAYER LAB", "선수 고급 기록", "2014/15부터 제공되는 xG, xA, 슈팅, 도움과 키패스를 시즌·선수별로 탐색합니다.")
    player_seasons = sorted(players[players.has_advanced_attack].season.unique(), reverse=True)
    with st.container(border=True, key="filter_advanced"):
        filter_intro("고급 기록 필터", "시즌과 최소 출전시간을 조합해 표본이 너무 적은 선수를 제외하고 비교할 수 있습니다.")
        season = st.selectbox("시즌", player_seasons)
        pool = players[(players.season.eq(season)) & players.has_advanced_attack].copy()
        max_minutes = max(1, int(pool.minutes.max()))
        default_minutes = 450 if max_minutes >= 450 else min(90, max_minutes)
        min_minutes = st.slider("최소 출전시간", 0, max_minutes, default_minutes, step=90)
        st.caption("필터 설명 · 최소 출전시간을 높이면 후보·단기 출전 선수가 제외됩니다. 90분 단위로 조절할 수 있습니다.")
    coverage(f"{season}: Understat 기반 선수 xG·xA·슈팅·키패스 제공 · 전체 패스는 별도 ‘패스 랩’에서 확인")
    pool = pool[pool.minutes.ge(min_minutes)]
    c = st.columns(4)
    c[0].metric("선수", len(pool))
    c[1].metric("팀 득점 합계", int(pool.goals.sum()))
    c[2].metric("팀 xG 합계", f"{pool.xg.sum():.1f}")
    c[3].metric("키패스 합계", int(pool.key_passes.sum()))

    left, right = st.columns([1.25, 1])
    with left:
        top_labels = pool.index.isin(pool.nlargest(min(6, len(pool)), "goals").index)
        fig = px.scatter(pool, x="xg", y="goals", size="minutes", color="position_group", hover_name="player", text=np.where(top_labels, pool.player, ""), title="득점 vs xG", labels={"xg":"xG","goals":"득점","position_group":"포지션"})
        fig.add_shape(type="line", x0=0, y0=0, x1=max(pool.xg.max(),pool.goals.max()), y1=max(pool.xg.max(),pool.goals.max()), line=dict(color="#98a2b3",dash="dash"))
        chart(fig, 500)
    with right:
        leaders = pool.nlargest(12,"xg").sort_values("xg")
        fig = px.bar(leaders, x="xg", y="player", orientation="h", text="xg", title="xG 상위 선수", color_discrete_sequence=[RED])
        fig.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        fig.update_yaxes(title="")
        chart(fig, 500)

    with st.container(border=True, key="filter_advanced_player"):
        filter_intro("선수 상세 선택", "목록을 눌러 한 명을 고르면 아래 여섯 개 핵심 기록이 해당 선수 값으로 바뀝니다.")
        player_label = st.selectbox("선수 상세", [f"{r.player} · {int(r.minutes):,}분" for r in pool.sort_values("minutes",ascending=False).itertuples()])
        st.caption("필터 설명 · 목록은 선택한 시즌의 출전시간이 많은 순서입니다.")
    player_name = player_label.rsplit(" · ",1)[0]
    row = pool[pool.player.eq(player_name)].iloc[0]
    c = st.columns(6)
    for col, label, fmt in [("goals","득점",".0f"),("assists","도움",".0f"),("xg","xG",".2f"),("xa","xA",".2f"),("shots","슈팅",".0f"),("key_passes","키패스",".0f")]:
        c[list(["goals","assists","xg","xa","shots","key_passes"]).index(col)].metric(label, format(row[col],fmt))
    table = pool[["player","position_group","games","minutes","goals","assists","shots","xg","xa","key_passes","goals_per90","xg_per90","xa_per90"]].sort_values("xg",ascending=False)
    st.dataframe(korean_table(table.round(3)), hide_index=True, width="stretch", height=520)


elif page == "패스 랩":
    hero("PASSING LAB", "패스 기록 검색", "FBref 원자료가 완전하게 남아 있는 2023/24와 2024/25 시즌의 전체 패스, 성공률과 전진 패스를 비교합니다.")
    passing = players[players.has_full_passing].copy()
    seasons_with_passes = sorted(passing.season.unique(), reverse=True)
    with st.container(border=True, key="filter_passing"):
        filter_intro("패스 기록 필터", "패스 원자료가 있는 시즌을 고르고 최소 출전시간을 조절해 비교 대상을 정합니다.")
        season = st.selectbox("패스 제공 시즌", seasons_with_passes)
        pool = passing[passing.season.eq(season)].copy()
        min_minutes = st.slider("최소 출전시간", 0, max(1,int(pool.minutes.max())), min(450,int(pool.minutes.max())), step=90)
        st.caption("필터 설명 · 출전시간 기준은 패스량과 성공률 산점도, 순위표, 상세 표에 동일하게 적용됩니다.")
    coverage(f"{season}: 전체 패스 시도·성공·성공률·전진 패스 제공. 2025/26은 공급처 변경으로 전체 패스 원자료가 없어 표시하지 않습니다.")
    pool = pool[pool.minutes.ge(min_minutes)]
    left, right = st.columns(2)
    with left:
        top = pool.nlargest(12,"passes_completed").sort_values("passes_completed")
        fig = px.bar(top, x="passes_completed", y="player", orientation="h", text="passes_completed", title="패스 성공 수", color_discrete_sequence=[BLUE])
        fig.update_traces(textposition="outside")
        fig.update_yaxes(title="")
        chart(fig, 500)
    with right:
        fig = px.scatter(pool, x="passes_attempted_per90", y="pass_completion_pct", size="minutes", hover_name="player", color="position_group", title="패스 볼륨과 성공률", labels={"passes_attempted_per90":"패스 시도/90","pass_completion_pct":"성공률(%)","position_group":"포지션"})
        chart(fig, 500)
    table = pool[["player","position_group","games","minutes","passes_completed","passes_attempted","pass_completion_pct","progressive_passes","key_passes","passes_completed_per90","progressive_passes_per90"]].sort_values("passes_completed",ascending=False)
    st.dataframe(korean_table(table.round(2)), hide_index=True, width="stretch", height=560)


elif page == "xG·슈팅 맵":
    hero("SHOT INTELLIGENCE", "xG·슈팅 맵", "2014/15~2021/22 Understat 슈팅 이벤트를 이용해 위치, 결과, 상황과 경기별 xG를 탐색합니다.")
    with st.container(border=True, key="filter_xg"):
        filter_intro("슈팅 맵 필터", "시즌 → 슈팅 주체 → 경기 순서로 선택합니다. 세 필터가 아래 KPI와 피치의 모든 점에 동시에 적용됩니다.")
        season = st.selectbox("슈팅 이벤트 제공 시즌", sorted(shots.season.unique(), reverse=True))
        season_shots = shots[shots.season.eq(season)].copy()
        side = st.radio("슈팅 주체", ["바이에른", "상대 팀", "전체"], horizontal=True)
        if side == "바이에른":
            season_shots = season_shots[season_shots.is_bayern_shot]
        elif side == "상대 팀":
            season_shots = season_shots[~season_shots.is_bayern_shot]
        match_options = ["시즌 전체"] + [f"{d:%Y-%m-%d} · {o}" for d,o in season_shots[["match_date","opponent"]].drop_duplicates().itertuples(index=False)]
        selected_match = st.selectbox("경기", match_options)
        st.caption("필터 설명 · ‘시즌 전체’는 선택한 주체의 모든 슈팅을 겹쳐 보여 줍니다. 한 경기를 고르면 그 경기 이벤트만 남습니다.")
    if selected_match != "시즌 전체":
        date_text, opponent = selected_match.split(" · ",1)
        season_shots = season_shots[(season_shots.match_date.eq(pd.Timestamp(date_text))) & season_shots.opponent.eq(opponent)]
        opponent_strip([opponent])
    coverage(f"{season}: 개별 슈팅 위치·xG·상황·슈팅 유형 제공. 2022/23 이후 경기별 슈팅 이벤트는 현재 통합 원자료에 없습니다.")
    c = st.columns(4)
    c[0].metric("슈팅", len(season_shots))
    c[1].metric("득점", int(season_shots.result.eq("Goal").sum()))
    c[2].metric("xG", f"{season_shots.xG.sum():.2f}")
    c[3].metric("슈팅당 xG", f"{season_shots.xG.mean():.3f}")
    shot_plot = season_shots.copy()
    shot_plot["결과"] = shot_plot.result.replace({
        "Goal": "득점", "SavedShot": "선방", "MissedShots": "빗나감",
        "BlockedShot": "차단", "ShotOnPost": "골대",
    })
    shot_plot["선수"] = shot_plot.player
    shot_plot["경기 시간(분)"] = shot_plot.minute
    shot_plot["상대팀"] = shot_plot.opponent
    shot_plot["상황"] = shot_plot.situation
    shot_plot["슈팅 유형"] = shot_plot.shotType
    shot_plot["피치 X"] = pd.to_numeric(shot_plot.X, errors="coerce") * 105
    shot_plot["피치 Y"] = pd.to_numeric(shot_plot.Y, errors="coerce") * 68
    fig = px.scatter(
        shot_plot, x="피치 X", y="피치 Y", size="xG", color="결과", hover_name="선수",
        hover_data=["경기 시간(분)", "상대팀", "상황", "슈팅 유형", "xG"], title="슈팅 위치 맵",
        color_discrete_map={"득점": RED, "선방": BLUE, "빗나감": "#aeb8c6", "차단": "#334155", "골대": "#f5a623"},
        size_max=24,
    )
    pitch_line = "rgba(226,235,242,.76)"
    pitch_fill = "rgba(10,42,34,.82)"
    fig.add_shape(type="rect", x0=0, x1=105, y0=0, y1=68, line=dict(color=pitch_line, width=2), fillcolor=pitch_fill, layer="below")
    fig.add_shape(type="line", x0=52.5, x1=52.5, y0=0, y1=68, line=dict(color=pitch_line, width=1.5), layer="below")
    fig.add_shape(type="circle", x0=43.35, x1=61.65, y0=24.85, y1=43.15, line=dict(color=pitch_line, width=1.5), layer="below")
    for x0, x1 in [(0, 16.5), (88.5, 105)]:
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=13.84, y1=54.16, line=dict(color=pitch_line, width=1.5), layer="below")
    for x0, x1 in [(0, 5.5), (99.5, 105)]:
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=24.84, y1=43.16, line=dict(color=pitch_line, width=1.5), layer="below")
    fig.add_shape(type="rect", x0=-2.44, x1=0, y0=30.34, y1=37.66, line=dict(color="#eaf0f5", width=2), fillcolor="rgba(255,255,255,.04)", layer="below")
    fig.add_shape(type="rect", x0=105, x1=107.44, y0=30.34, y1=37.66, line=dict(color="#eaf0f5", width=2), fillcolor="rgba(255,255,255,.04)", layer="below")
    for x in (11, 52.5, 94):
        fig.add_shape(type="circle", x0=x-.28, x1=x+.28, y0=34-.28, y1=34+.28, line=dict(color=pitch_line), fillcolor=pitch_line, layer="below")
    fig.add_layout_image(
        dict(
            source=asset_uri(ASSETS / "fc_bayern_logo.svg"), xref="x", yref="y",
            x=52.5, y=34, sizex=14.5, sizey=14.5, xanchor="center", yanchor="middle",
            sizing="contain", opacity=.13, layer="above",
        )
    )
    fig.add_annotation(x=8, y=65.2, text="바이에른 진영 · 우리 골대", showarrow=False, font=dict(color="rgba(255,255,255,.58)", size=12))
    fig.add_annotation(x=97, y=65.2, text="상대 진영 · 공격 골대", showarrow=False, font=dict(color="rgba(255,255,255,.72)", size=12))
    fig.update_xaxes(range=[-3.4, 108.4], title="공격 방향 →", showgrid=False, showticklabels=False, zeroline=False, fixedrange=True)
    fig.update_yaxes(range=[-.8, 68.8], title="", showgrid=False, showticklabels=False, zeroline=False, fixedrange=True, scaleanchor="x", scaleratio=1)
    fig.update_layout(legend=dict(orientation="h", y=1.08, x=.98, xanchor="right"), hovermode="closest")
    st.markdown('<div class="pitch-note"><span>왼쪽: 바이에른 진영·우리 골대</span><span>모든 슈팅은 오른쪽 공격 방향으로 정규화</span><span>오른쪽: 상대 골대</span></div>', unsafe_allow_html=True)
    chart(fig, 680)


elif page == "AI 모델":
    hero("MATCH AI", "예측 모델 검증", "시간순 분리와 경기 전 정보만 사용해 승·무·패 예측 모델의 실제 일반화 성능을 검증합니다.")
    metrics = pd.read_csv(DATA / "09_model_metrics.csv")
    importance = pd.read_csv(DATA / "10_model_feature_importance.csv")
    coverage("모델 학습은 표본 부족을 피하기 위해 분데스리가 전체 경기로 수행 · 서비스 화면은 바이에른 분석에 집중")

    best = metrics.sort_values("macro_f1", ascending=False).iloc[0]
    c = st.columns(4)
    c[0].metric("최고 모델", MODEL_LABELS.get(best.model, best.model), "Macro-F1 기준")
    c[1].metric("테스트 정확도", f"{best.accuracy:.1%}", "612경기")
    c[2].metric("균형 정확도", f"{best.balanced_accuracy:.1%}", "클래스별 성능 균형")
    c[3].metric("Macro-F1", f"{best.macro_f1:.1%}", "승·무·패 평균")

    st.markdown(
        '<div class="split-strip">'
        '<div class="split-item"><b>학습 · 6,732경기</b><span>2001/02–2022/23</span></div>'
        '<div class="split-item"><b>검증 · 306경기</b><span>2023/24</span></div>'
        '<div class="split-item"><b>테스트 · 612경기</b><span>2024/25–2025/26</span></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    long = metrics.melt(id_vars="model", value_vars=["accuracy","balanced_accuracy","macro_f1"], var_name="metric", value_name="score")
    long["모델"] = long.model.replace(MODEL_LABELS)
    long["평가지표"] = long.metric.map({"accuracy":"정확도","balanced_accuracy":"균형 정확도","macro_f1":"Macro-F1"})
    left, right = st.columns([1.15, 1])
    with left:
        fig = px.bar(
            long, x="score", y="모델", color="평가지표", barmode="group", orientation="h", text="score",
            title="모델별 시간순 테스트 성능",
            color_discrete_map={"정확도": RED, "균형 정확도": BLUE, "Macro-F1": "#7b8493"},
            labels={"score": "점수"},
        )
        fig.update_traces(texttemplate="%{text:.1%}", textposition="outside")
        fig.update_xaxes(range=[0, .62], tickformat=".0%", title="점수")
        fig.update_yaxes(title="")
        fig.update_layout(legend=dict(orientation="h", y=1.12))
        chart(fig, 500)
    with right:
        confusion = np.array([[117, 27, 64], [71, 16, 65], [52, 24, 176]])
        row_pct = confusion / confusion.sum(axis=1, keepdims=True)
        heat_text = [[f"{count}경기<br>{pct:.1%}" for count, pct in zip(row, pct_row)] for row, pct_row in zip(confusion, row_pct)]
        fig = go.Figure(go.Heatmap(
            z=row_pct,
            x=["원정승", "무승부", "홈승"],
            y=["원정승", "무승부", "홈승"],
            text=heat_text,
            texttemplate="%{text}",
            colorscale=[[0, "#141b26"], [.45, "#296b98"], [1, RED]],
            textfont=dict(color="#ffffff"),
            showscale=False,
            hovertemplate="실제 %{y}<br>예측 %{x}<br>%{text}<extra></extra>",
        ))
        fig.update_layout(title="검증 선택 모델 혼동행렬 · 랜덤 포레스트")
        fig.update_xaxes(title="예측 결과", side="bottom")
        fig.update_yaxes(title="실제 결과", autorange="reversed")
        chart(fig, 500)

    section("예측에 영향을 준 주요 변수")
    top_features = importance.nlargest(12, "importance").sort_values("importance")
    fig = px.bar(
        top_features, x="importance", y="feature_label", orientation="h", text="importance",
        title="랜덤 포레스트 변수 중요도 TOP 12",
        color="importance", color_continuous_scale=[[0, "#b7d5e8"], [1, RED]],
        labels={"importance": "중요도", "feature_label": "변수"},
    )
    fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    fig.update_layout(coloraxis_showscale=False)
    fig.update_xaxes(title="중요도")
    fig.update_yaxes(title="")
    chart(fig, 510)

    st.markdown(
        '<div class="model-insight"><b>해석:</b> 단순 최다 클래스 예측보다 모든 모델이 개선됐지만, '
        '무승부 구분은 여전히 가장 어렵습니다. 따라서 이 결과는 확정 점수 예측이 아니라 '
        '경기 전 승·무·패 가능성을 비교하는 보조 지표로 사용하는 것이 적절합니다.</div>',
        unsafe_allow_html=True,
    )
    section("모델 성능 비교표")
    model_table = korean_table(metrics.round(4))
    for col in ["정확도", "균형 정확도", "Macro-F1"]:
        model_table[col] = model_table[col].map(lambda value: f"{value:.1%}")
    st.dataframe(model_table, hide_index=True, width="stretch", height=185)
    coverage("현재 경기의 득점·슈팅·카드는 피처에서 제외하고, 경기 직전 Elo·최근 폼·시즌 누적 PPG·휴식일만 사용합니다.")


elif page == "데이터 제공 범위":
    hero("DATA GOVERNANCE", "데이터 제공 범위", "시즌별로 어떤 지표를 검색할 수 있는지 명확히 표시합니다. 공백은 0이 아니라 원자료 미제공입니다.")
    labels = {
        "player_archive":"1군 출전 선수", "match_results":"경기 결과", "match_shots_cards":"경기 슈팅·카드", "match_xg":"경기 xG",
        "player_xg_xa_shots":"선수 xG·xA", "player_full_passing":"선수 전체 패스",
    }
    matrix = available.set_index("season")[list(labels)].rename(columns=labels).astype(int).T
    fig = px.imshow(matrix, color_continuous_scale=[[0,"#141b26"],[1,RED]], aspect="auto", text_auto=True, title="시즌별 데이터 가용성 (1=제공, 0=미제공)")
    fig.update_coloraxes(showscale=False)
    fig.update_xaxes(tickangle=-45, side="bottom")
    chart(fig,420)
    coverage("전 시즌 선수 명단·출전·득점·도움은 제공됩니다. xG·xA·패스가 없는 과거 시즌의 결측값은 평균이나 예측값으로 대체하지 않았습니다.")
    st.dataframe(korean_table(available), hide_index=True, width="stretch", height=520)
    section("데이터 출처")
    st.dataframe(korean_table(sources), hide_index=True, width="stretch")
    st.caption("FC Bayern München 및 Bundesliga 로고는 식별 목적으로 사용되며, 본 프로젝트는 구단·DFL의 공식 서비스가 아닙니다.")

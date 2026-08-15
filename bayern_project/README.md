# FC Bayern Intelligence Hub

1990/91부터 2025/26까지 FC Bayern München의 Bundesliga 기록을 중심으로 구성한 데이터·분석·Streamlit 통합 프로젝트입니다. 다크 스타디움 테마, 공식 역사 사진형 홈, 선수 페이스온, 상대팀 엠블럼, 풀 피치 xG 맵을 포함합니다.

## 실행

Python 3.11 또는 3.12를 권장합니다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m streamlit run app.py
```

브라우저가 자동으로 열리지 않으면 `http://localhost:8501`로 접속하세요.

## 데이터 제공 구간

| 기록 | 제공 구간 | 비고 |
|---|---|---|
| 남자 1군 공식전 출전 선수 | 1990/91–2025/26 | 282명·950 선수-시즌, 1경기 이상 출전 기준 |
| 경기 결과·득점 | 1990/91–2025/26 | 전 시즌 연속 |
| 경기 슈팅·유효슈팅·코너·카드 | 2000/01–2025/26 | 2002/03 원자료 공백 |
| 경기별 xG와 슈팅 이벤트 | 2014/15–2021/22 | Understat shot events |
| 선수 xG·xA·슈팅·도움·키패스 | 2014/15–2025/26 | 시즌 집계 |
| 선수 전체 패스·성공률·전진 패스 | 2023/24–2024/25 | 2025/26 원자료 미제공 |

공백은 0이 아니라 원자료 미제공을 뜻합니다. 과거 기록을 추정값으로 채우지 않았습니다.

## 주요 파일

- `app.py`: 바이에른 전문 Streamlit 대시보드
- `outputs/BAYERN_UNIFIED_DATA_1990_2026.xlsx`: 한 파일로 정리한 Excel 데이터 마트
- `data/01_bayern_matches_1990_2026.csv`: 바이에른 경기 1행 단위
- `data/02_bayern_season_summary.csv`: 바이에른 시즌 1행 단위
- `data/03_bayern_rival_summary.csv`: 상대 팀 1행 단위
- `data/04_bayern_player_seasons_2014_2026.csv`: 선수×시즌 1행 단위
- `data/05_bayern_player_passing_2023_2025.csv`: 전체 패스 제공 선수×시즌
- `data/06_bayern_shot_events_2014_2022.csv`: 개별 슈팅 1행 단위
- `data/07_data_availability_by_season.csv`: 시즌별 검색 가능 지표
- `data/08_source_manifest.csv`: 출처와 URL
- `data/11_bayern_player_season_history_1990_2026.csv`: 950개 선수×시즌 공식전 기록
- `data/12_bayern_player_archive_1990_2026.csv`: 282명 통합 선수 경력
- `data/13_opponent_crest_urls.csv`: 상대팀 엠블럼 URL과 출처
- `scripts/build_bayern_dataset.py`: 통합 데이터 재생성 코드
- `scripts/build_player_archive.py`: 시즌별 1군 출전 선수 아카이브 재생성 코드

## 화면

- 홈: FC Bayern 공식 사진·자료 기반 125년 역사·Mia San Mia·알리안츠 아레나와 장기 KPI
- 역사·시대 분석: 순위·득점·실점 추세
- 시즌 기록 검색: 시즌별 경기와 실제 제공 지표
- 라이벌 분석: 상대 전적·승률·득실 우위
- 선수 아카이브: 1990/91 이후 출전 선수 전원 검색·페이스온·시즌 경력·리더보드
- 선수 고급 기록: xG·xA·슈팅·도움·키패스
- 패스 랩: 전체 패스·성공률·전진 패스
- xG·슈팅 맵: 우리 골대·중앙선·센터서클·상대 골대를 모두 포함한 풀 피치 슈팅 위치·결과·상황
- AI 모델: 한국어 성능 비교·혼동행렬·변수 중요도와 시간순 검증 해석
- 데이터 제공 범위: 시즌별 가용성·출처

## 출처

- AllBundesligaGamesEver / Kicker-derived data
- Football-Data.co.uk via Datahub
- Understat player and shot-event datasets
- FBref snapshots distributed through Kaggle datasets
- Transfermarkt public season performance pages
- OpenLigaDB team metadata (상대팀 엠블럼)
- FC Bayern 공식 역사·알리안츠 아레나 페이지 (홈 사진·역사 설명)

정확한 URL은 `data/08_source_manifest.csv`에 포함되어 있으며, 통합 Excel의 `Sources` 시트에는 핵심 경기·선수 데이터 출처가 정리되어 있습니다.

화면 글꼴은 넥슨 공식 배포본 `NEXON Football Gothic L`을 앱에 내장해 사용합니다. 넥슨 폰트 저작권 안내와 다운로드는 <https://brand.nexon.com/ko/ci-brand-guidelines/typeface>에서 확인할 수 있습니다.

## 주의

선수 출전·득점·도움 합계는 모든 공식대회 기준입니다. 단순 등록만 되고 공식전에 출전하지 않은 선수는 선수 아카이브에서 제외했습니다.

본 프로젝트는 교육·포트폴리오용이며 FC Bayern München, Bundesliga 또는 DFL의 공식 서비스가 아닙니다. 로고는 식별 목적으로만 사용했습니다. 모델 결과를 베팅이나 재정적 의사결정에 사용하지 마세요.

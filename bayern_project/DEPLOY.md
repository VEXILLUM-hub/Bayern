# GitHub·Streamlit Cloud 배포

## GitHub

프로젝트 폴더에서 다음을 실행합니다.

```powershell
git init
git add .
git commit -m "Build FC Bayern Intelligence Hub"
git branch -M main
git remote add origin https://github.com/YOUR_ID/fc-bayern-intelligence.git
git push -u origin main
```

## Streamlit Community Cloud

1. <https://share.streamlit.io/>에서 Create app을 선택합니다.
2. 위 저장소와 `main` 브랜치를 선택합니다.
3. Main file path에 `app.py`를 입력합니다.
4. Python 3.12를 선택하고 Deploy를 누릅니다.

별도 API 키나 비밀값은 필요하지 않습니다.

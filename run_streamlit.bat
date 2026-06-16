@echo off
echo ============================================
echo   Panel2Wire — Streamlit Electrical Analyzer
echo ============================================
echo.
echo Installing dependencies...
pip install -r requirements.txt --quiet
echo.
echo Starting Streamlit server...
echo Open your browser at: http://localhost:8501
echo.
streamlit run app.py
pause

#!/bin/bash
echo "============================================"
echo "  Panel2Wire — Streamlit Electrical Analyzer"
echo "============================================"
echo ""
echo "Installing dependencies..."
pip3 install -r requirements.txt --quiet
echo ""
echo "Starting Streamlit at http://localhost:8501"
streamlit run app.py

#!/bin/bash
# One-click launcher: Streamlit dashboard (macOS / Linux)
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
PY=python3; command -v python3 >/dev/null 2>&1 || PY=python
$PY -c "import streamlit, sklearn, pandas, numpy" >/dev/null 2>&1 || {
  echo "Installing required packages (first run only)..."
  $PY -m pip install -r requirements.txt || exit 1
}
echo "Starting dashboard at http://localhost:8501 ..."
$PY -m streamlit run app/streamlit_app.py --server.port 8501

#!/usr/bin/env bash
# SmartSwingAgent — Start backend + frontend (Linux/Mac/WSL)
set -e

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# Create required folders
mkdir -p logs data/ml_models

echo "[SmartSwingAgent] Starting backend on :8000 ..."
uvicorn backend.api.main:app --host 0.0.0.0 --port 8000 --reload &
BACKEND_PID=$!

echo "[SmartSwingAgent] Starting frontend on :5173 ..."
cd frontend && npm run dev &
FRONTEND_PID=$!
cd "$ROOT"

echo ""
echo "  Backend  → http://localhost:8000"
echo "  Frontend → http://localhost:5173"
echo "  API docs → http://localhost:8000/docs"
echo ""
echo "Press Ctrl+C to stop all services."

cleanup() {
  echo ""
  echo "Shutting down..."
  kill $BACKEND_PID $FRONTEND_PID 2>/dev/null
  exit 0
}
trap cleanup INT TERM

wait

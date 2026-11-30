#!/usr/bin/env bash
# One-command LOCAL demo: preflight checks, a warm-up generation (so the first sentence in front of the instructor is as fast as the rest), then the app on localhost.
# Usage: scripts/demo_local.sh [port]      (works offline: the text encoder is bundled in app/model/minilm)
set -e
cd "$(dirname "$0")/.."
PORT="${1:-8501}"
PY=".venv/bin/python"; [ -x "$PY" ] || PY="python3"
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
echo "== preflight =="
[ -f app/model/t2m_ema.safetensors ] || { echo "MISSING app/model/t2m_ema.safetensors (run: python scripts/fetch_models.py)"; exit 1; }
[ -d app/model/minilm ] || { echo "MISSING app/model/minilm (text encoder)"; exit 1; }
if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader; else echo "no NVIDIA GPU: CPU mode (slower; a dense sentence can take about a minute)"; fi
"$PY" - <<'PYEOF'
import time
from text2mario.utils.env import bootstrap_env
bootstrap_env()
from text2mario.app.service import LevelService
t0 = time.time(); svc = LevelService()
print(f"model loaded in {time.time()-t0:.1f}s on {svc.device}")
for text in ("4 pipes and 3 enemies", "3 pipes and 4 enemies, 1 enemy before the first pipe and 3 enemies after the last pipe"):
    t1 = time.time(); r = svc.run(text, seed=1234, w=7.5, width=48, fast=True, verify=True, auto_widen=True, only_described=True)
    a = r.level["verification"]["adherence"]["status"]
    print(f"warm-up '{text[:44]}': {a} in {time.time()-t1:.1f}s")
    assert a == "met", "warm-up sentence was not met: do not demo until this is fixed"
PYEOF
echo "== starting the app on http://127.0.0.1:${PORT}  (Ctrl+C to stop) =="
exec "$PY" -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port "$PORT" --server.headless true --browser.gatherUsageStats false

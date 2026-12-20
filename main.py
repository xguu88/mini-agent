"""Mini-Agent 根目录快捷启动入口。"""

from __future__ import annotations

import sys
from pathlib import Path

# 确保未执行 `pip install -e .` 时也能直接运行 `python main.py`
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from mini_agent.cli import run_cli  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(run_cli())

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

DEBUG_LOG_PATH = Path(__file__).resolve().parent.parent / "agentic_debug.log"


def write_debug_log(stage: str, payload: dict[str, Any]) -> None:
    record = {"timestamp": datetime.now().isoformat(timespec="seconds"), "stage": stage, **payload}
    with DEBUG_LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

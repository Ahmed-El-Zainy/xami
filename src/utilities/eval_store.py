import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List

from src.config.config_settings import settings


class EvalStore:
    def __init__(self) -> None:
        self.base_dir = Path(getattr(settings, 'EVALS_DIR', 'data/evals'))
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.file_path = self.base_dir / 'evaluations.jsonl'

    def append(self, record: Dict[str, Any]) -> None:
        try:
            rec = dict(record)
            if 'created_at' not in rec:
                rec['created_at'] = datetime.utcnow().isoformat()
            with open(self.file_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        except Exception:
            pass

    def list(self, limit: int = 100) -> List[Dict[str, Any]]:
        try:
            out: List[Dict[str, Any]] = []
            if not self.file_path.exists():
                return out
            with open(self.file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        out.append(json.loads(line))
                    except Exception:
                        continue
            return out[-limit:]
        except Exception:
            return []


eval_store = EvalStore()



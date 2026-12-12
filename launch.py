"""Launch another experiment without replacing a completed result."""
from datetime import datetime
import json
from pathlib import Path
import sys

import run

ROOT = Path(__file__).resolve().parent


def launch():
    path = ROOT / "config.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if (ROOT / cfg["output_dir"]).exists():
        base = cfg["output_dir"] + "_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        output = base
        suffix = 1
        while (ROOT / output).exists():
            output = base + "_" + str(suffix)
            suffix += 1
        cfg["output_dir"] = output
        (ROOT / "_work").mkdir(exist_ok=True)
        path = ROOT / "_work" / (Path(output).name + "_config.json")
        path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    sys.argv = [str(ROOT / "run.py"), "--config", str(path)]
    run.main()


if __name__ == "__main__":
    launch()

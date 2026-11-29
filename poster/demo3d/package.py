"""Zip everything the demo needs on another computer.

    python poster/demo3d/package.py      # writes data/demo/rover-demo.zip

The zip holds the code, the three.js file, the trained world model (so the other
computer shows the same behaviour without training) and the recorded replay.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]

CODE = ("contracts", "evaluation", "retrieval", "sim", "stubs", "worldmodel")
EXTRA = ("experiments/member1-simulator.json", "experiments/rq1/worldmodel.yaml",
         "experiments/rq2/learners_mixed.yaml", "experiments/rq2/results/rq2_real_summary.csv",
         "data/demo/vendor/three.min.js", "data/demo/vendor/three.LICENSE",
         *(f"poster/demo3d/{name}" for name in
           ("README.md", "engine.py", "live.py", "live.js", "results.py", "viewer.html")))
REQUIREMENTS = "numpy>=1.24\npyyaml>=6.0\ntorch>=2.0\n"
BAT = r"""@echo off
cd /d "%~dp0"
set PY=python
where py >nul 2>nul && set PY=py -3
%PY% -c "import numpy, torch, yaml" >nul 2>nul && goto run
if not exist .venv\Scripts\python.exe (
  echo Setting up Python packages. This needs the internet once and takes a few minutes.
  %PY% -m venv .venv || goto fail
)
set PY=.venv\Scripts\python.exe
%PY% -c "import numpy, torch, yaml" >nul 2>nul || %PY% -m pip install -r requirements-demo.txt || goto fail
:run
%PY% poster\demo3d\live.py
goto end
:fail
echo.
echo Setup failed. Open replay.html instead: it needs no Python.
:end
pause
"""
SH = """#!/bin/sh
cd "$(dirname "$0")" || exit 1
PY=python3
if ! $PY -c "import numpy, torch, yaml" 2>/dev/null; then
  [ -x .venv/bin/python ] || $PY -m venv .venv || exit 1
  PY=.venv/bin/python
  $PY -c "import numpy, torch, yaml" 2>/dev/null || $PY -m pip install -r requirements-demo.txt || exit 1
fi
exec $PY poster/demo3d/live.py
"""
README = """ROVER MEMORY RETRIEVAL: 3D DEMO

LIVE DEMO (needs Python 3.10 or newer, and Chrome or Edge)
  Windows:    double-click START_HERE.bat
  Mac/Linux:  sh start.sh
The first start on a new computer installs numpy, PyYAML and PyTorch
(internet needed once, a few hundred MB). Later starts need no internet.
Keep the black window open while presenting. Close it to stop.

BACKUP (needs only a browser)
  Double-click replay.html: three recorded drives in the same 3D view.

TEST BOTH ON THE PRESENTATION COMPUTER BEFORE THE DAY.
"""


def main() -> None:
    from engine import LiveDemo
    from worldmodel.predictor import _cache_key

    demo = LiveDemo()  # makes sure the trained model is in the cache
    model = Path(demo.bundle.cfg["cache_dir"]) / f"{_cache_key(demo.bundle)}.pt"
    files = [ROOT / name for name in EXTRA]
    for folder in CODE:
        files += [p for p in sorted((ROOT / folder).rglob("*"))
                  if p.is_file() and p.suffix in (".py", ".json", ".yaml", ".html")
                  and not p.name.startswith(("test_", "conftest")) and "__pycache__" not in p.parts]
    files.append(model)
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise SystemExit(f"missing files: {missing}")
    replay = ROOT / "data/demo/demo3d.html"
    if not replay.is_file():
        raise SystemExit("build the replay first: python poster/demo3d/export.py")

    out = ROOT / "data/demo/rover-demo.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for path in files:
            z.write(path, f"rover-demo/{path.relative_to(ROOT).as_posix()}")
        z.write(replay, "rover-demo/replay.html")
        z.writestr("rover-demo/requirements-demo.txt", REQUIREMENTS)
        z.writestr("rover-demo/START_HERE.bat", BAT.replace("\n", "\r\n"))
        z.writestr("rover-demo/start.sh", SH)
        z.writestr("rover-demo/READ_ME_FIRST.txt", README.replace("\n", "\r\n"))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(files) + 5} files)")


if __name__ == "__main__":
    main()

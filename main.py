import runpy
from pathlib import Path

PIPELINE = Path(__file__).resolve().parent / "pipeline"

for script in sorted(PIPELINE.glob("*.py")):
    print(f"\n===== {script.name}")
    runpy.run_path(str(script), run_name="__main__")
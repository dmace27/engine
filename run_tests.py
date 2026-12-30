# runs every tests/test_*.py file and exits nonzero if any of them fails
# usage: .venv/bin/python run_tests.py
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

failed = []
for path in sorted((ROOT / "tests").glob("test_*.py")):
    print(f"--- {path.name}", flush=True)
    if subprocess.run([sys.executable, str(path)], cwd=ROOT).returncode != 0:
        failed.append(path.name)

if failed:
    sys.exit(f"FAILED: {failed}")
print("all tests passed")

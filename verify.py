"""Run all finite checks with Python's standard library."""
from pathlib import Path
import subprocess
import sys

for filename in ("meixner.py", "shear.py", "variance.py", "catchecks.py", "clock.py", "cubic.py", "digitcheck.py", "units.py", "tails.py"):
    subprocess.run([sys.executable, "-B", str(Path(__file__).with_name(filename))],
                   check=True)


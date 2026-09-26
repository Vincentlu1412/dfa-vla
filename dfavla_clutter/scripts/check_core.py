"""Run tests without requiring an editable package installation."""
import os
from pathlib import Path
import subprocess
import sys
root=Path(__file__).resolve().parents[1]
env=dict(os.environ,PYTHONPATH=str(root))
raise SystemExit(subprocess.call([sys.executable,'-m','pytest',str(root/'tests'),'-q'],env=env,cwd=root))

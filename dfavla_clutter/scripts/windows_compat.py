"""Optional Windows-only fixes for the pinned robosuite 1.4.1 wheel.

The wheel incorrectly searches for mujoco.dll in robosuite/utils and overrides
GLFW with Linux EGL. Patch only the active virtual environment, never system Python.
Linux RunPod users do not need this script.
"""
import importlib.util
import platform
import sys
from pathlib import Path

if platform.system() != "Windows":
    raise SystemExit("Not Windows; nothing to patch")
if sys.prefix == sys.base_prefix:
    raise SystemExit("Activate a virtual environment first")
spec = importlib.util.find_spec("robosuite")
p = Path(spec.origin).parent / "utils" / "binding_utils.py"
text = p.read_text(encoding="utf8")
fixes = [
    ('ctypes.WinDLL(os.path.join(os.path.dirname(__file__), "mujoco.dll"))',
     'ctypes.WinDLL(os.path.join(os.path.dirname(mujoco.__file__), "mujoco.dll"))'),
    ('if macros.MUJOCO_GPU_RENDERING and os.environ.get("MUJOCO_GL", None) not in ["osmesa", "glx"]:',
     'if _SYSTEM != "Windows" and macros.MUJOCO_GPU_RENDERING and os.environ.get("MUJOCO_GL", None) not in ["osmesa", "glx"]:')
]
for old, new in fixes:
    if old in text:
        text = text.replace(old, new)
    elif new not in text:
        raise SystemExit("Unexpected robosuite source version; refusing blind modification")
p.write_text(text, encoding="utf8")
print("Applied documented Windows GLFW/DLL compatibility patch")

# hook-quantus.py
# The backend discovers plugins at runtime (iterdir() + importlib.import_module), which
# PyInstaller can't see statically. Several plugin folders are namespace packages (no
# __init__.py), which collect_submodules() skips, so walk the source tree instead.
from pathlib import Path
import quantus
from PyInstaller.utils.hooks import collect_data_files

_root = Path(quantus.__file__).parent

hiddenimports = []
for py in _root.rglob("*.py"):
    if "__pycache__" in py.parts:
        continue
    parts = list(py.relative_to(_root.parent).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    hiddenimports.append(".".join(parts))

# .py copies on disk (discovery lists folders with iterdir()) plus data files such as RSK_data_501.mat
datas = collect_data_files("quantus", include_py_files=True)

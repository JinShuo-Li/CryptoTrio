"""Initialize optional DLL search paths for a Windows conda-based venv."""

import os
from pathlib import Path
import sys

_DLL_HANDLES = []
if sys.platform == "win32":
    library_bin = Path(sys.base_prefix) / "Library/bin"
    if library_bin.is_dir():
        os.environ["PATH"] = str(library_bin) + os.pathsep + os.environ.get("PATH", "")
        _DLL_HANDLES.append(os.add_dll_directory(str(library_bin)))

"""goalX football analytics package.

Use UTF-8 for Windows CLI output so progress bars and symbols remain usable
under legacy PowerShell code pages.
"""

import sys

if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8", errors="backslashreplace")

del sys

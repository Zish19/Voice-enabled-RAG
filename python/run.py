import os
import sys
from pathlib import Path

PYTHON_ROOT = str(Path(__file__).resolve().parent)
if PYTHON_ROOT not in sys.path:
    sys.path.insert(0, PYTHON_ROOT)

if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "7860"))
    host = os.environ.get("HOST", "0.0.0.0")
    uvicorn.run("app.main:app", host=host, port=port)

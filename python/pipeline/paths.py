from pathlib import Path

PYTHON_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PYTHON_ROOT.parent
DATA_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_INDEX_PATH = DATA_PROCESSED_DIR / "index.faiss"
DEFAULT_CORPUS_PATH = DATA_PROCESSED_DIR / "corpus.parquet"
DEFAULT_PIDS_PATH = DATA_PROCESSED_DIR / "chunk_pids.json"
DEFAULT_MODEL_DIR = REPO_ROOT / "models" / "onnx-int8"

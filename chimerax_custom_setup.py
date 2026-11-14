import sys
from pathlib import Path

repo_dir = str(Path(__file__).resolve().parent)

if repo_dir not in sys.path:
    sys.path.insert(0, repo_dir)
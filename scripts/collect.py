"""Run the collector without installing the package (Windows, macOS and Linux).

    python scripts/collect.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from curtail.collect import main  # noqa: E402

if __name__ == "__main__":
    main()

"""Step 1 — acquire/clean data, document quality, create leakage-safe splits."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import clean, load_raw, write_prepared_artifacts  # noqa: E402


def main() -> None:
    df = load_raw()
    cleaned, report = clean(df)
    write_prepared_artifacts(cleaned, report)
    print("Data preparation complete")
    for key, value in report.items():
        print(f"  {key:24s} {value}")


if __name__ == "__main__":
    main()

"""Export a privacy-minimized offline reasoner table for anonymous review.

The raw disk cache can contain free-text rationales. The release artifact keeps
only the SHA-1 payload key and the two quantities consumed by SC-EARL:
``direction`` and ``confidence``. An empty rationale preserves the
``PropagationHypothesis`` schema. No prompt text, ticker, date, credential,
endpoint metadata, or personal path is exported.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = (
    REPO / "outputs" / "cache_fullscale_pretest" / "llm_cache.json"
)
DEFAULT_TARGET = REPO / "data_frozen_reasoner" / "llm_outputs.json"


def export(source: Path, target: Path) -> int:
    raw = json.loads(source.read_text(encoding="utf-8"))
    frozen: dict[str, dict[str, object]] = {}
    for key in sorted(raw):
        row = raw[key]
        direction = int(row["direction"])
        confidence = float(row["confidence"])
        if direction not in {-1, 0, 1}:
            raise ValueError(f"invalid direction for {key}: {direction}")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"invalid confidence for {key}: {confidence}")
        frozen[key] = {
            "direction": direction,
            "confidence": confidence,
            "rationale": "",
        }

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(frozen, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return len(frozen)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    args = parser.parse_args()
    count = export(args.source.resolve(), args.target.resolve())
    print(f"exported {count} frozen outputs to {args.target}")


if __name__ == "__main__":
    main()

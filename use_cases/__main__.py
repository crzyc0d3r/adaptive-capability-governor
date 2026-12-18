"""CLI runner for practical use cases (`python -m use_cases`)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from . import USE_CASE_MODULES, run_all_use_cases


def _format_human_summary(payload: dict[str, Any]) -> str:
    lines = [
        "========================================================================",
        " Adaptive Capability Governor - Practical Use Cases",
        "========================================================================",
    ]
    for entry in payload["use_cases"]:
        lines.append(f"\n[{entry['slug']}] {entry['title']}")
        lines.append(f"  Summary: {entry['summary']}")
        for key, value in sorted(entry["metrics"].items()):
            lines.append(f"  - {key}: {value}")
    lines.append("\n========================================================================")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="use_cases",
        description="Run practical offline use cases for adaptive-capability-governor.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--only",
        type=str,
        default="",
        help="Optional single use-case slug to execute.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    args = parser.parse_args(argv)

    if args.only:
        slug_map = {mod.SLUG: mod for mod in USE_CASE_MODULES}
        if args.only not in slug_map:
            parser.error(f"unknown use case '{args.only}'; choose from {sorted(slug_map)}")
        payload = {"use_cases": [slug_map[args.only].run_use_case(seed=args.seed)]}
    else:
        payload = run_all_use_cases(seed=args.seed)

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(_format_human_summary(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""python -m asyncroscopy.agents.context show "<request>" | check | where"""

from __future__ import annotations

import argparse
import sys

from asyncroscopy.agents.context import check, gather, where


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m asyncroscopy.agents.context", description="What an agent is told, and where it is edited.")
    sub = parser.add_subparsers(dest="command", required=True)
    show = sub.add_parser("show", help="print what a request brings into the model's context, with the files it came from")
    show.add_argument("request")
    show.add_argument("--notes-budget", type=int, default=1500, help="characters of instrument notes (default 1500)")
    sub.add_parser("check", help="list skills and reference rows that cannot be used, and why")
    sub.add_parser("where", help="list the folders and files this machine reads")
    args = parser.parse_args(argv)
    if args.command == "show":
        for part in gather(args.request, args.notes_budget):
            print(f"=== {part.channel}: {len(part.text)} characters")
            for f in part.files:
                print(f"  from {f}")
            for note in part.notes:
                print(f"  ! {note}")
            print(part.text or "  (nothing)")
            print()
        return 0
    if args.command == "check":
        problems = check()
        print("\n".join(problems) if problems else "No problems found.")
        return 1 if problems else 0
    for label, path in where():
        print(f"{label}: {path if path is not None else '(not set)'}{'' if path is None or path.exists() else '  (does not exist yet)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

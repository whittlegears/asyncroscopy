"""python -m asyncroscopy.agents.context show "<request>" | check | where | adopt  (show, where, adopt: --stack <stack_id> [--simulated])"""

from __future__ import annotations

import argparse
import sys

from asyncroscopy.agents.context import check, gather, stack_info, where


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m asyncroscopy.agents.context", description="What an agent is told, and where it is edited.")
    sub = parser.add_subparsers(dest="command", required=True)
    show = sub.add_parser("show", help="print what a request brings into the model's context, with the files it came from")
    show.add_argument("request")
    show.add_argument("--notes-budget", type=int, default=1500, help="characters of instrument notes (default 1500)")
    sub.add_parser("check", help="list skills and reference rows that cannot be used, and why")
    shown = sub.add_parser("where", help="list the folders and files this machine reads")
    adopt = sub.add_parser("adopt", help="move the top-level INSTRUMENT.md, LESSONS.md and experiments/ into one stack's folder")
    for cmd in (show, shown, adopt):
        cmd.add_argument("--stack", required=cmd is adopt, help="the stack's stack_id, as endpoint_info reports it (tango://host:port)")
        cmd.add_argument("--simulated", action="store_true", help="the stack is a twin (endpoint_info memory_simulated)")
    args = parser.parse_args(argv)
    stack = stack_info(getattr(args, "stack", None), getattr(args, "simulated", False))
    if args.command == "adopt":
        from asyncroscopy.agents.memory import Memory

        try:
            moved = Memory.from_env(stack).adopt_unscoped()
        except ValueError as exc:
            print(f"Not moved: {exc}", file=sys.stderr)
            return 1
        print("\n".join(f"moved to {p}" for p in moved) if moved else "Nothing at the top of the memory folder to move.")
        return 0
    if args.command == "show":
        for part in gather(args.request, args.notes_budget, stack):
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
    for label, path in where(stack):
        print(f"{label}: {path if path is not None else '(not set)'}{'' if path is None or path.exists() else '  (does not exist yet)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

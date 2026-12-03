"""Command line: `python -m casefile <command>`."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from casefile.ledger import LedgerError, read_events
from casefile.tracing import render_trace, trace_entries


def _trace(args: argparse.Namespace) -> int:
    events = read_events(args.ledger)
    if args.json:
        print(json.dumps([e.model_dump(mode="json") for e in trace_entries(events)], indent=2))
    else:
        print(render_trace(events))
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="casefile")
    commands = parser.add_subparsers(dest="command", required=True)
    trace = commands.add_parser("trace", help="print the trace of one case from its ledger")
    trace.add_argument("ledger", type=Path, help="a ledger file, for example runs/<case>.jsonl")
    trace.add_argument("--json", action="store_true", help="print the entries as JSON")
    trace.set_defaults(run=_trace)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return args.run(args)
    except LedgerError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

"""Command line: `python -m casefile <command>`."""

import argparse
import json
import os
import sys
import time
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from pydantic import JsonValue

from casefile.ledger import LedgerError, read_events
from casefile.llm.fake import Fault, FaultInjector, FaultSpecError, parse_fault
from casefile.llm.port import LLMClient
from casefile.llm.registry import build_client, compose, key_variable
from casefile.llm.settings import SettingsError, load_settings
from casefile.lookups import Lookups
from casefile.paths import CONFIG_DIR
from casefile.pipeline import CaseOutcome, case_id_of, run_case
from casefile.report import PricingError, case_report, load_pricing, render_report, runs_report
from casefile.rulebook import RulebookError, load_rulebook
from casefile.tracing import attempt_lines, render_trace, score_text, trace_entries


class CliError(Exception):
    """The command cannot start: its input is missing or unusable."""


def _read_application(path: Path) -> dict[str, JsonValue]:
    try:
        application = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise CliError(f"cannot read application {path}: {error}") from error
    if not isinstance(application, dict):
        raise CliError(f"application {path} must be a JSON object")
    return application


def _client(args: argparse.Namespace, fault: Fault | None) -> LLMClient:
    """The retrying client the run uses, with the fault (if any) injected beneath the retries.

    Without a client from the caller, `.env` in the working directory is read and the
    configured adapter is built. A client from the caller (tests) is wrapped the same way.
    """

    def wrap(client: LLMClient) -> LLMClient:
        return FaultInjector(client, fault) if fault else client

    if args.llm is None:
        load_dotenv(Path(".env"))
    settings = load_settings(os.environ, CONFIG_DIR / "models.yaml")
    if args.llm is None:
        return build_client(settings, wrap=wrap, sleep=args.sleep)
    return compose(settings, args.llm, args.llm, wrap=wrap, sleep=args.sleep)


def _failed_step(outcome: CaseOutcome) -> dict[str, JsonValue] | None:
    failed = [event.data for event in outcome.events if event.type == "step_failed"]
    return failed[0] if failed else None


def _failure_text(failed: dict[str, JsonValue]) -> str:
    """`<step> failed after N attempts (...)`, from the attempts recorded for that step."""
    reason = failed.get("failure") or f"failed: {failed['error']}"
    return f"{failed['step']} {reason}"


def _summary(outcome: CaseOutcome, ledger_path: Path) -> str:
    record = outcome.record
    lines = [f"CASE {record.case_id}   as of {record.as_of.isoformat()}"]
    for entry in trace_entries(outcome.events):
        tokens = f"{entry.tokens_used['total']:,} tokens"
        lines.append(f"  {entry.step:<15}{entry.status:<11}{tokens:>14}{entry.duration_ms:>9,} ms")
        lines += [f"  {line}" for line in attempt_lines(entry)[1:]]
    rules = ", ".join(rule.rule_id for rule in record.fired_rules) or "none"
    decision = f"DECISION {record.decision} | {score_text(record)} | rules fired: {rules}"
    parts = [decision, f"status: {record.status}"]
    failed = _failed_step(outcome)
    parts += [_failure_text(failed)] if failed else []
    return "\n".join([*lines, f"LEDGER {ledger_path}", " | ".join(parts)])


# The settings that decide what each route sends, next to the provider's own key.
_ROUTE_VARIABLES = {
    "primary": ("CASEFILE_MODEL_FAST", "CASEFILE_MODEL_STRONG"),
    "fallback": (
        "CASEFILE_FALLBACK_MODEL_FAST",
        "CASEFILE_FALLBACK_MODEL_STRONG",
        "CASEFILE_FALLBACK_BASE_URL",
    ),
}
_REJECTED = "LLMRequestRejected"
_REFERRED = "The case was referred for human review."


def _rejections(outcome: CaseOutcome) -> dict[str, dict[str, JsonValue]]:
    """The first rejected model call on each route (primary, fallback), with its step."""
    calls = [
        call | {"step": entry.step}
        for entry in trace_entries(outcome.events)
        for call in entry.model_calls
        if str(call.get("error", "")).startswith(_REJECTED)
    ]
    found: dict[str, dict[str, JsonValue]] = {}
    for call in calls:
        found.setdefault(str(call.get("role", "primary")), call)
    return found


def _configuration_error(role: str, call: dict[str, JsonValue], *, completed: bool) -> str:
    provider = call.get("provider")
    names = [key_variable(provider), *_ROUTE_VARIABLES.get(role, ())]
    check = ", ".join(name for name in names if name)
    other = "fallback" if role == "primary" else "primary"
    ending = f"The {other} answered, so the case was completed." if completed else _REFERRED
    return (
        f"configuration error: the {role} provider ({provider or 'unnamed'}) rejected the "
        f"{call['step']} request\n"
        f"  {call['error']}\n"
        "  It was not retried on that provider: the same request would be rejected again.\n"
        f"  Check in .env: {check}\n"
        f"  {ending}"
    )


def _exit_code(outcome: CaseOutcome) -> int:
    """0 when the run ended as designed. 3 when a provider rejected a request outright.

    That holds even when the other provider answered and the case completed: a wrong key
    or model id must not go unnoticed behind a working fallback.
    """
    rejections = _rejections(outcome)
    completed = _failed_step(outcome) is None
    for role, call in rejections.items():
        print(_configuration_error(role, call, completed=completed), file=sys.stderr)
    return 3 if rejections else 0


def _run(args: argparse.Namespace) -> int:
    application = _read_application(args.application)
    rulebook = load_rulebook(CONFIG_DIR / "underwriting_rules.yaml")
    as_of = args.as_of or date.today()
    llm = _client(args, parse_fault(args.inject_fault) if args.inject_fault else None)
    ledger_path = args.runs_dir / f"{case_id_of(application)}.jsonl"
    outcome = run_case(
        application,
        llm=llm,
        lookups=Lookups(as_of=as_of, lookback_years=rulebook.claims_lookback_years),
        rulebook=rulebook,
        as_of=as_of,
        ledger_path=ledger_path,
    )
    print(_summary(outcome, ledger_path))
    return _exit_code(outcome)


def _trace(args: argparse.Namespace) -> int:
    events = read_events(args.ledger)
    if args.json:
        print(json.dumps([e.model_dump(mode="json") for e in trace_entries(events)], indent=2))
    else:
        print(render_trace(events))
    return 0


def _report(args: argparse.Namespace) -> int:
    ledgers = sorted(args.runs_dir.glob("*.jsonl")) if args.runs_dir.is_dir() else []
    if not ledgers:
        raise CliError(f"no ledger files (*.jsonl) in {args.runs_dir}")
    pricing = load_pricing(args.pricing)
    report = runs_report([case_report(read_events(path), pricing) for path in ledgers])
    if args.json:
        print(report.model_dump_json(indent=2))
    else:
        print(render_report(report, str(args.runs_dir), pricing))
    return 0


def _report_parser(commands: argparse._SubParsersAction) -> None:
    report = commands.add_parser("report", help="cost and latency from a directory of ledgers")
    report.add_argument("runs_dir", type=Path, help="a directory of ledger files (*.jsonl)")
    report.add_argument("--pricing", type=Path, default=CONFIG_DIR / "pricing.yaml")
    report.add_argument("--json", action="store_true", help="print the report as JSON")
    report.set_defaults(run=_report)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="casefile")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run one application through the pipeline")
    run.add_argument("application", type=Path, help="an application file (JSON)")
    run.add_argument("--as-of", type=date.fromisoformat, help="evaluation date, YYYY-MM-DD")
    run.add_argument("--runs-dir", type=Path, default=Path("runs"), help="where the ledger goes")
    run.add_argument(
        "--inject-fault",
        metavar="STEP:KIND[:COUNT]",
        help="fail a step's model calls, for example risk_scoring:timeout:1 (a drill)",
    )
    run.set_defaults(run=_run)
    trace = commands.add_parser("trace", help="print the trace of one case from its ledger")
    trace.add_argument("ledger", type=Path, help="a ledger file, for example runs/<case>.jsonl")
    trace.add_argument("--json", action="store_true", help="print the entries as JSON")
    trace.set_defaults(run=_trace)
    _report_parser(commands)
    return parser


_USAGE_ERRORS = (CliError, FaultSpecError, LedgerError, SettingsError, RulebookError, PricingError)


def main(
    argv: Sequence[str] | None = None,
    *,
    llm: LLMClient | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Run a command. For tests, `llm` replaces the configured adapter and `sleep` the wait."""
    args = _parser().parse_args(argv)
    args.llm, args.sleep = llm, sleep
    try:
        return args.run(args)
    except _USAGE_ERRORS as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

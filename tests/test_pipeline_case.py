"""Whole cases through the pipeline, on scripted model replies. No real model."""

from pathlib import Path

from casefile.ledger import Event, read_events
from casefile.pipeline import CaseOutcome, run_case
from casefile.rulebook import Rulebook
from tests.builders import AS_OF
from tests.scripted import application, repository_lookups, scripted_llm

CASE = "APP-1001"


def _run(rulebook: Rulebook, case_id: str = CASE, **options: object) -> CaseOutcome:
    return run_case(
        application(case_id),
        llm=scripted_llm(case_id),
        lookups=repository_lookups(rulebook),
        rulebook=rulebook,
        as_of=AS_OF,
        **options,
    )


def _of(events: tuple[Event, ...], event_type: str, step: str) -> Event:
    return next(e for e in events if e.type == event_type and e.data.get("step") == step)


def test_run_case_opens_the_case_with_its_id_date_and_rulebook_version(rulebook: Rulebook) -> None:
    opened = _run(rulebook).events[0]

    assert (opened.type, opened.case_id) == ("case_opened", CASE)
    assert opened.data["as_of"] == AS_OF.isoformat()
    assert opened.data["rulebook_version"] == rulebook.rulebook_version
    assert opened.data["application"] == application(CASE)


def test_run_case_runs_intake_then_enrichment_each_started_committed_and_completed(
    rulebook: Rulebook,
) -> None:
    events = _run(rulebook).events

    assert [(e.type, e.data.get("step")) for e in events[1:7]] == [
        ("step_started", "intake"),
        ("proposal_committed", "intake"),
        ("step_completed", "intake"),
        ("step_started", "enrichment"),
        ("proposal_committed", "enrichment"),
        ("step_completed", "enrichment"),
    ]


def test_run_case_enrichment_receives_the_facts_intake_committed(rulebook: Rulebook) -> None:
    events = _run(rulebook).events

    committed = {f["fact_id"]: f for f in _of(events, "proposal_committed", "intake").data["facts"]}
    received = _of(events, "step_started", "enrichment").data["input"]["facts"]
    assert len(received) == 9
    assert [
        (f["field"], f["value"])
        == (committed[f["fact_id"]]["field"], committed[f["fact_id"]]["value"])
        for f in received
    ] == [True] * 9


def test_run_case_enrichment_commits_verified_facts_from_the_lookups(rulebook: Rulebook) -> None:
    outcome = _run(rulebook)

    current = outcome.record.current
    assert (current["year_built"].status, current["year_built"].source) == (
        "verified",
        "property_record",
    )
    assert (current["flood_zone"].value, current["prior_claims_count"].status) == (
        "low",
        "verified",
    )
    assert outcome.record.committed_steps[:2] == ["intake", "enrichment"]


def test_run_case_step_completed_carries_the_tokens_of_every_model_call(rulebook: Rulebook) -> None:
    events = _run(rulebook).events

    intake = _of(events, "step_completed", "intake").data
    enrichment = _of(events, "step_completed", "enrichment").data
    assert intake["tokens_used"] == {"input": 3080, "output": 440, "total": 3520}
    assert enrichment["tokens_used"] == {"input": 6310, "output": 255, "total": 6565}
    assert (len(intake["model_calls"]), len(enrichment["model_calls"])) == (1, 3)


def test_run_case_with_a_ledger_path_writes_every_event_to_that_file(
    rulebook: Rulebook, tmp_path: Path
) -> None:
    path = tmp_path / "runs" / f"{CASE}.jsonl"

    outcome = _run(rulebook, ledger_path=path)

    assert tuple(read_events(path)) == outcome.events


def test_run_case_no_model_request_contains_the_case_id(rulebook: Rulebook) -> None:
    llm = scripted_llm(CASE)

    run_case(
        application(CASE),
        llm=llm,
        lookups=repository_lookups(rulebook),
        rulebook=rulebook,
        as_of=AS_OF,
    )

    requests = [request.system + repr(request.messages) for request in llm.requests]
    assert len(requests) >= 4
    assert [CASE in request for request in requests] == [False] * len(requests)


def test_run_case_runs_risk_scoring_after_enrichment(rulebook: Rulebook) -> None:
    events = _run(rulebook).events

    assert [(e.type, e.data.get("step")) for e in events[7:10]] == [
        ("step_started", "risk_scoring"),
        ("proposal_committed", "risk_scoring"),
        ("step_completed", "risk_scoring"),
    ]


def test_run_case_risk_scoring_receives_the_verified_facts_enrichment_committed(
    rulebook: Rulebook,
) -> None:
    events = _run(rulebook).events

    verified = {f["fact_id"] for f in _of(events, "proposal_committed", "enrichment").data["facts"]}
    received = _of(events, "step_started", "risk_scoring").data["input"]
    by_field = {fact["field"]: fact for fact in received["facts"]}
    assert by_field["has_sprinklers"]["fact_id"] in verified
    assert (by_field["flood_zone"]["status"], by_field["flood_zone"]["source"]) == (
        "verified",
        "location_hazard",
    )
    assert (by_field["has_alarm"]["status"], received["building_age_years"]) == (
        "self_reported",
        31,
    )
    assert "business_name" not in by_field


def test_run_case_score_and_band_are_computed_in_code_from_the_chosen_weights(
    rulebook: Rulebook,
) -> None:
    outcome = _run(rulebook)

    committed = _of(outcome.events, "proposal_committed", "risk_scoring").data
    weights = [factor["weight"] for factor in committed["proposal"]["factors"]]
    assert "score" not in committed["proposal"]
    assert committed["score"] == round(rulebook.scoring.base_score + sum(weights), 6) == 0.1
    assert (outcome.record.score, outcome.record.band) == (0.1, "approve")

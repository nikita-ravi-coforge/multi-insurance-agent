"""Run a case on its scripted model replies and write the ledger, without a real model.

    python -m tests.replay APP-1001
    python -m casefile trace runs/replay/APP-1001.jsonl

The replies come from `tests/fixtures/llm/<case>/`. The lookups, the gatekeeper, the
rulebook and the ledger are the real ones.
"""

import sys

from casefile.pipeline import run_case
from casefile.rulebook import load_rulebook
from tests.builders import AS_OF, REPO_ROOT, RULEBOOK_PATH
from tests.scripted import application, repository_lookups, scripted_llm


def main(case_id: str) -> None:
    rulebook = load_rulebook(RULEBOOK_PATH)
    path = REPO_ROOT / "runs" / "replay" / f"{case_id}.jsonl"
    path.unlink(missing_ok=True)  # a replay is rebuilt each time; real runs are never replaced
    run_case(
        application(case_id),
        llm=scripted_llm(case_id),
        lookups=repository_lookups(rulebook),
        rulebook=rulebook,
        as_of=AS_OF,
        ledger_path=path,
    )
    print(f"wrote {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1])

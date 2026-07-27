"""Runs the 5 hand-verified scenarios from docs/mvp_product_spec.md section 10
against the live agent and reports the citation-gate result for each.

Usage: uv run python -m scripts.run_eval
"""

from __future__ import annotations

import uuid

from dotenv import load_dotenv

load_dotenv()

from src.agent.app import build_agent  # noqa: E402
from src.agent.verification import verify_citation  # noqa: E402
from src.db import get_sqlalchemy_url  # noqa: E402

SCENARIOS = [
    ("Scenario 1 (Easy)", "Is it safe to remove the fuser right after turning off the printer?"),
    (
        "Scenario 2 (Easy-Medium)",
        "I'm about to remove the printer's hard disk drive. What precaution does the manual call out before I start, and why does it matter?",
    ),
    (
        "Scenario 3 (Medium)",
        "Walk me through the full fuser removal procedure, step by step, including what the diagrams show for each step.",
    ),
    (
        "Scenario 4 (Medium-Hard)",
        "When disconnecting the two connectors during HDD removal, is there anything I need to be careful about with one of them specifically?",
    ),
    (
        "Scenario 5 (Hard)",
        "What happens if I skip rotating the blue fuser handles and just try to pull the fuser straight out?",
    ),
]


def main() -> None:
    agent = build_agent(db_url=get_sqlalchemy_url())
    # Unique per invocation -- a fixed "eval-{name}" session id persists across
    # script runs (PostgresDb-backed sessions), so a later run's agent sees an
    # earlier run's stored history via add_history_to_context and can believe
    # it already searched when it didn't do so on THIS run, failing the
    # citation gate for a spurious reason unrelated to answer quality.
    run_id = uuid.uuid4().hex[:8]

    for name, question in SCENARIOS:
        print(f"\n{'=' * 80}\n{name}: {question}\n{'=' * 80}")

        session_id = f"eval-{run_id}-{name}"
        first_output = agent.run(question, session_id=session_id)
        first_result = verify_citation(first_output)
        print(f"\n--- Attempt 1 answer ---\n{first_output.content}")
        print(f"\n--- Attempt 1 gate: passed={first_result.passed} reason={first_result.reason} quote={first_result.quote!r} ---")

        if first_result.passed:
            continue

        from src.agent.app import RETRY_CORRECTION_PROMPT

        retry_output = agent.run(RETRY_CORRECTION_PROMPT, session_id=session_id)
        retry_result = verify_citation(retry_output)
        print(f"\n--- Attempt 2 (retry) answer ---\n{retry_output.content}")
        print(f"\n--- Attempt 2 gate: passed={retry_result.passed} reason={retry_result.reason} quote={retry_result.quote!r} ---")


if __name__ == "__main__":
    main()

"""Regression test for per-collection agent instructions
(src/agent/instructions.py, src/agent/collections.py).

The system prompt used to hardcode "You are a technical assistant for HP
printer service and repair manuals" and was reused verbatim for the Tamil
Grade-8 science textbook agent -- a tutor persona answering from a school
textbook, not a repair manual. This guards that each collection gets its own
persona/citation wording, while the literal "Figure <id>" anchor
`verify_image_grounding` depends on (src/agent/verification.py) still shows
up for every collection.
"""

from __future__ import annotations

from src.agent.collections import COLLECTIONS
from src.agent.instructions import build_citation_system_prompt
from src.agent.verification import extract_figure_numbers_from_citation_block


def test_each_collection_gets_a_distinct_persona_in_its_system_prompt():
    hp = COLLECTIONS["hp_printer_manual"]
    tn = COLLECTIONS["tn_grade8_science_tamil"]

    hp_prompt = build_citation_system_prompt(hp.persona, hp.citation_label, hp.citation_example)
    tn_prompt = build_citation_system_prompt(tn.persona, tn.citation_label, tn.citation_example)

    assert "HP printer" in hp_prompt
    assert "HP printer" not in tn_prompt
    assert "tutor" in tn_prompt.lower()
    assert hp_prompt != tn_prompt


def test_citation_figure_anchor_survives_templating_for_every_collection():
    for config in COLLECTIONS.values():
        prompt = build_citation_system_prompt(config.persona, config.citation_label, config.citation_example)
        assert f"{config.citation_label}: {config.citation_example}" in prompt
        assert extract_figure_numbers_from_citation_block(prompt), (
            f"{config.collection_id}'s citation example must still contain a 'Figure <id>' token"
        )

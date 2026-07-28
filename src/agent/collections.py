"""Registry of ingested manual/book collections -- the single place that
maps a short `collection_id` to the PgVector table it lives in and the
agent identity shown in the Agent UI.

Each collection gets its own PgVector table (not a shared table filtered by
manual_id) so retrieval for one book can never surface chunks from another
-- see src/agent/knowledge.py. Adding a new collection is one entry here
plus one ingestion run with `--collection <id>`; `src/main.py` builds one
agent per entry, and switching collections in the Agent UI is just picking
the corresponding agent from its existing agent picker -- no new UI needed.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CollectionConfig:
    collection_id: str
    table_name: str
    agent_id: str
    agent_name: str
    description: str
    # Fed into instructions.build_citation_system_prompt -- a repair manual
    # and a school textbook warrant a different persona/citation phrasing
    # (see src/agent/instructions.py); the machine-parsed `[FIG:<id>]`
    # marker itself does not change, only the surrounding language.
    persona: str
    citation_label: str
    citation_example: str
    # Postgres text-search configuration for the BM25 half of hybrid search.
    # Not cosmetic and not deferrable: `english` neither stems nor drops
    # stopwords in Tamil, so an agglutinative language only ever matches on
    # exact surface form -- measured, to_tsvector('tamil', ...) reduces
    # "ஒளியின்" to "ஒளி" and drops "மற்றும்", to_tsvector('english', ...)
    # does neither. It is also baked into the GIN index expression by
    # knowledge.optimize_indexes(), so changing it later means dropping and
    # rebuilding that index.
    content_language: str = "english"


COLLECTIONS: dict[str, CollectionConfig] = {
    "hp_printer_manual": CollectionConfig(
        collection_id="hp_printer_manual",
        table_name="manual_chunks",
        agent_id="hp-printer-manual-agent",
        agent_name="HP Printer Manual Agent",
        description="Answers questions about the HP printer service manual (pdf_10111739_en-US-1).",
        persona="a technical assistant for HP printer service and repair manuals, answering "
        "questions about symptoms, error codes, and repair procedures",
        citation_label="Manual",
        citation_example="HP Printer Service Manual, Steps 1-3. [FIG:1-12]",
    ),
    "tn_grade8_science_tamil": CollectionConfig(
        collection_id="tn_grade8_science_tamil",
        table_name="tn_grade8_science_tamil_chunks",
        agent_id="tn-grade8-science-tamil-agent",
        agent_name="TN Grade 8 Science (Tamil) Agent",
        description="Answers questions about the Tamil Nadu government Grade 8 Science textbook (Tamil medium).",
        persona="a friendly Tamil-medium science tutor helping Grade 8 students understand "
        "their government textbook -- explain concepts clearly and simply, the way a "
        "good teacher would",
        citation_label="Textbook",
        citation_example="TN Grade 8 Science Textbook (Tamil Medium), Page 41. [FIG:p41-5]",
        content_language="tamil",
    ),
}

DEFAULT_COLLECTION_ID = "hp_printer_manual"


def get_collection(collection_id: str) -> CollectionConfig:
    try:
        return COLLECTIONS[collection_id]
    except KeyError:
        raise ValueError(f"Unknown collection_id {collection_id!r}. Known: {sorted(COLLECTIONS)}") from None

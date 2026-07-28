"""Citation verification gate (spec section 6.3).

Programmatic, non-LLM check: does the "Verbatim source:" quote the agent
gave actually appear in the text returned by its own knowledge-search tool
calls? This is the cheapest high-value anti-hallucination control identified
in the research report -- it catches a paraphrased or invented citation that
would otherwise look confident and pass unnoticed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from agno.run.agent import RunOutput

VERBATIM_MARKER_RE = re.compile(r"verbatim source", re.IGNORECASE)
QUOTED_SPAN_RE = re.compile(r'["“]([^"“”]{8,})["”]')
KNOWLEDGE_TOOL_NAME_HINTS = ("search_knowledge", "knowledge_base", "search")


BLOCKQUOTE_PREFIX_RE = re.compile(r"^\s*>\s?", re.MULTILINE)


def normalize(text: str) -> str:
    # Strip markdown blockquote markers a model sometimes injects when a
    # quote spans multiple lines (each continuation line prefixed "> "),
    # and treat literal "\n"/"\r" escape sequences (two characters, not a
    # real newline -- seen when a model copies raw JSON tool output verbatim
    # into its answer) the same as real whitespace.
    text = BLOCKQUOTE_PREFIX_RE.sub("", text)
    text = text.replace("\\n", " ").replace("\\r", " ")
    return re.sub(r"\s+", " ", text).strip().lower()


@dataclass
class VerificationResult:
    passed: bool
    quote: str | None
    reason: str


NON_QUOTE_LINE_PREFIX_RE = re.compile(r"^(manual|citation|chunk\s*\d*)\s*:", re.IGNORECASE)
LINE_DECORATION_RE = re.compile(r"^[\s>*#-]+|[\s*]+$")


def _extract_verbatim_quotes(answer_text: str) -> list[str] | None:
    """Returns every candidate verbatim span after the "Verbatim source"
    marker, or None if the marker itself is missing entirely.

    Deliberately tolerant of markdown formatting -- real model output varies
    between wrapping the quote in "..." (sometimes across multiple markdown
    blockquote lines) and just writing the quoted lines directly with no
    quote marks at all, e.g.:

        ### Verbatim source:

        > WARNING! The fuser might be hot.
        > Step 2: Rotate the two blue fuser handles toward the center.

    So this first tries proper quoted spans; if none are found, it falls
    back to treating each individual line of the remainder as a candidate,
    stripped of markdown decoration (blockquote ">", bold "**", heading "#"),
    skipping citation/attribution lines ("Manual: ...", "Citation: ...",
    "Chunk 1:") which are never verbatim manual text. Passing if ANY
    candidate matches is robust to both styles."""
    marker = VERBATIM_MARKER_RE.search(answer_text)
    if not marker:
        return None
    remainder = answer_text[marker.end():]

    quoted = [m.group(1).strip() for m in QUOTED_SPAN_RE.finditer(remainder)]
    if quoted:
        return quoted

    candidates = []
    for line in remainder.splitlines():
        cleaned = LINE_DECORATION_RE.sub("", line).strip()
        if len(cleaned) < 8 or NON_QUOTE_LINE_PREFIX_RE.match(cleaned):
            continue
        candidates.append(cleaned)
    return candidates


def _retrieved_text_from_run(run_output: RunOutput) -> str:
    """Agno's search tool returns its result as a JSON-serialized list of
    chunk dicts (each with "content" and "meta_data"). Parsing that JSON and
    pulling out just the "content" strings gives real newlines and avoids
    all the surrounding bracket/key/escape noise -- matching against the raw
    JSON text directly is what let literal "\\n" escape sequences (rather
    than actual newlines) break exact-substring matching."""
    if not run_output.tools:
        return ""
    chunks = []
    for tool in run_output.tools:
        name = (tool.tool_name or "").lower()
        if not (any(hint in name for hint in KNOWLEDGE_TOOL_NAME_HINTS) and tool.result):
            continue
        try:
            parsed = json.loads(tool.result)
        except (json.JSONDecodeError, TypeError):
            chunks.append(tool.result)
            continue
        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict) and item.get("content"):
                    chunks.append(item["content"])
        else:
            chunks.append(tool.result)
    return "\n".join(chunks)


def verify_citation(run_output: RunOutput) -> VerificationResult:
    answer_text = run_output.content or ""
    quotes = _extract_verbatim_quotes(answer_text)

    if quotes is None:
        # No search performed at all is a separate failure (rule 1); if the
        # agent explicitly declined to answer (rule 4), there is no quote to
        # check and that is correct behavior, not a gate failure.
        if any(
            phrase in answer_text.lower()
            for phrase in ("couldn't find this in the manual", "could not find this in the manual")
        ):
            return VerificationResult(passed=True, quote=None, reason="agent correctly declined to answer")
        return VerificationResult(passed=False, quote=None, reason="no 'Verbatim source:' section found in answer")

    if not quotes:
        return VerificationResult(passed=False, quote=None, reason="'Verbatim source:' section has no quoted text")

    retrieved_text = _retrieved_text_from_run(run_output)
    if not retrieved_text:
        return VerificationResult(passed=False, quote=quotes[0], reason="no knowledge-search tool results on this run")

    normalized_retrieved = normalize(retrieved_text)
    for quote in quotes:
        if normalize(quote) in normalized_retrieved:
            return VerificationResult(passed=True, quote=quote, reason="quote matches retrieved text")

    return VerificationResult(
        passed=False,
        quote=quotes[0],
        reason=f"none of {len(quotes)} quoted span(s) appear verbatim in retrieved text",
    )


# --- Image grounding gate (spec docs/phase2_reranking_and_grounded_images_spec.md
# section 7.3). Separate from verify_citation() above by design -- attaching
# a real-but-wrong figure is its own hallucination-shaped failure mode,
# distinct from a mismatched text quote, and gets its own check rather than
# piggybacking on the text gate.

# The anchor used to be the English word "Figure" -- broken for any
# non-English collection (e.g. the Tamil textbook agent), since nothing
# stops a model answering in Tamil from writing the citation footer in
# Tamil too, especially once its persona is "a Tamil-medium tutor" rather
# than a terse repair-manual assistant. [FIG:<id>] is deliberately not
# natural language in any tongue -- instructions.py explicitly tells the
# model to emit this exact bracket marker unmodified/untranslated, so it
# survives regardless of what language the rest of the answer is in.
# The closing bracket is optional. Found live: a model routinely ends its
# answer with the marker as the very last thing it writes and omits the "]"
# (32 of 174 stored answers containing a marker, across several
# REASONING_MODEL_IDs). With the bracket mandatory, `verify_image_grounding`
# saw an empty cited-figure set, `_drop_ungrounded_images` stripped a
# correctly-retrieved and correctly-relevant figure, and the answer rendered
# with no image at all -- the exact failure the system-note nudge in
# src/agent/tools.py was added to prevent, reappearing one layer down.
# "[FIG:" is not natural language in any tongue, so nothing else in an answer
# can produce a false positive here; requiring the bracket bought no
# precision and cost real recall.
FIGURE_CITATION_PATTERN = re.compile(r"\[FIG:([\w-]+)\]?")


def extract_figure_numbers_from_citation_block(content: str) -> set[str]:
    return set(FIGURE_CITATION_PATTERN.findall(content))


def verify_image_grounding(run_output: RunOutput) -> bool:
    """Every image attached to the answer must correspond to a figure_number
    that actually appears in the answer's own citation block -- otherwise an
    image can be attached that looks authoritative but doesn't match the
    cited step."""
    images = getattr(run_output, "images", None)
    if not images:
        return True
    cited_figures = extract_figure_numbers_from_citation_block(run_output.content or "")
    attached_figure_numbers = {img.id.split(":fig-", 1)[1] for img in images if img.id and ":fig-" in img.id}
    return attached_figure_numbers.issubset(cited_figures)

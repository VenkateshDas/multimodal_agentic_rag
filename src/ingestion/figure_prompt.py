"""Figure-understanding via Qwen3.5-9B on OpenRouter (spec section 4).

This is the highest-leverage step in the pipeline: it turns a raw figure
crop into a structured, type-aware description -- a callout->step binding
for a repair-manual-style diagram, or a real descriptive summary (labels
transcribed, structure/process/trend described) for a conceptual diagram,
chart, or photograph, the shapes a non-procedural document's figures
actually take. Only `overall_description` + `labels_transcribed` (see
`as_vlm_description_text`) get embedded/searched, so a prompt that only
knows how to describe callout diagrams silently produces a low-quality,
unfindable description for every other figure type -- this generalization
was found live against a real Tamil-medium science textbook, where a
prompt written for the HP printer manual made every figure describe
correctly as "no callouts visible" but left `overall_description` thin,
because the prompt never asked for anything else. See
docs/mvp_product_spec.md section 4 for the original design rationale.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
from typing import Callable
import os
from dataclasses import dataclass, field

from openai import AsyncOpenAI
from PIL import Image
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
FIGURE_MODEL_ID = "qwen/qwen3.5-9b"

# Cap concurrent OpenRouter calls -- there is no batch-API discount for this
# provider (spec section 5/8), so cost control comes from bounded concurrency
# and only calling this model on pages Docling already flagged as figure pages.
MAX_CONCURRENT_FIGURE_CALLS = 8

PROMPT_TEMPLATE = """\
You are analyzing one figure from a document page. This document could be a hardware
service/repair manual, a school or reference textbook, or any other technical or
educational source -- so figures in it can be any of several genuinely different kinds:

- A callout/procedure diagram: numbered circular markers (①②③ or plain numbers in
  circles/boxes) with arrows pointing to specific parts, handles, screws, connectors, or
  directions of motion, usually tied to a numbered procedure step.
- A conceptual or labeled diagram: e.g. a biological/technical cross-section, a
  process/cycle diagram, a map, or an illustration with text labels but no numbered
  callout markers or arrows.
- A chart or graph: axes, plotted data, a legend.
- A plain photograph, or a decorative/iconographic image with no informational content
  of its own.

Look at the image and determine which of these it actually is before describing it --
do not assume it is a callout/procedure diagram by default.

FIGURE CAPTION (from the document): "{figure_caption}"
NEARBY TEXT CONTEXT (from the same page, for grounding -- this may be numbered
procedure steps, or it may be ordinary prose/paragraph text; use whichever kind is
actually present, and treat neither as guaranteed to exist):
{numbered_step_text}

Analyze the image and respond in this exact JSON structure:

{{
  "diagram_type": "exploded_view | step_illustration | conceptual_diagram | chart_or_graph | photograph | schematic | other",
  "callouts": [
    {{
      "callout_number": "<the number shown in the diagram, as a string>",
      "points_to": "<specific part/handle/screw/connector/location/label the arrow or marker indicates>",
      "action_shown": "<what motion/action the arrow shows, e.g. 'rotate toward center', 'pull upward', 'slide out'; null if the callout is a static label, not an action>",
      "matches_step": "<the step number from NEARBY TEXT CONTEXT this callout corresponds to, or null if no numbered step is present in NEARBY TEXT CONTEXT or no clear match>"
    }}
  ],
  "labels_transcribed": ["<any text labels, legend entries, axis titles, or in-figure captions visibly printed inside the image itself, transcribed verbatim -- empty list if none>"],
  "overall_description": "<3-5 sentence plain-language description, sufficient for someone who cannot see the image to understand it. Tailor this to the actual diagram_type: for a callout/procedure diagram, describe the physical setup and what each callout does; for a conceptual/labeled diagram, describe the structure, process, or relationship it depicts, using concrete nouns and the same vocabulary the surrounding text would use; for a chart/graph, describe what is plotted, the axes, and the overall trend or pattern shown -- not just 'a chart'; for a photograph, describe the scene and what it is illustrating in context. This text is the ONLY thing about this figure that gets indexed for search, so a vague description makes the figure unfindable later -- always do real descriptive work, regardless of type.>",
  "warnings_depicted": "<any hazard visually depicted, e.g. heat symbol, ESD symbol, sharp edge icon; null if none>"
}}

Rules:
- Only report callouts you can actually see, with visible numbered markers and arrows.
  An empty callouts list is correct and expected for a conceptual diagram, chart, or
  photograph that has no numbered markers -- never invent callouts to fill the field.
- If a callout's target is ambiguous, say so in "points_to" rather than guessing confidently.
- "matches_step" must reference a step number that literally appears in NEARBY TEXT
  CONTEXT -- never invent a step number, and leave it null whenever NEARBY TEXT CONTEXT
  contains no numbered steps at all (e.g. it is ordinary prose, or absent).
- Respond with only the JSON object, no other text.
"""


@dataclass
class FigureUnderstanding:
    diagram_type: str
    callouts: list[dict]
    overall_description: str
    warnings_depicted: str | None
    labels_transcribed: list[str] = field(default_factory=list)

    @property
    def callout_step_map(self) -> dict[str, str | None]:
        # The model is asked for "matches_step" as a string, but reasoning
        # models over OpenRouter don't always honor JSON-schema-adjacent type
        # hints in free-form prompts -- some figures come back with a JSON
        # integer (e.g. 3) instead of "3". Normalize to string so downstream
        # step-number lookups (which compare against str(step_index)) don't
        # silently miss a real match.
        normalized = {}
        for c in self.callouts:
            value = c.get("matches_step")
            normalized[c["callout_number"]] = str(value) if value is not None else None
        return normalized

    def as_vlm_description_text(self) -> str:
        """Human-readable rendering -- this is what gets embedded/searched,
        per spec section 4 (raw JSON is kept but not embedded directly).

        `labels_transcribed` matters just as much as `callouts` here for a
        non-procedural figure (a labeled diagram, a chart's axis titles) --
        without it, a figure with real in-image text but zero callout
        markers would render down to just `overall_description`, the
        weakest-recall case this generalization was written to fix."""
        lines = [self.overall_description]
        for c in self.callouts:
            action = f", action: {c['action_shown']}" if c.get("action_shown") else ""
            step = f" (matches step {c['matches_step']})" if c.get("matches_step") else ""
            lines.append(f"Callout {c['callout_number']}: points to {c['points_to']}{action}{step}.")
        if self.labels_transcribed:
            lines.append(f"Labels shown in figure: {', '.join(self.labels_transcribed)}.")
        if self.warnings_depicted:
            lines.append(f"Warning depicted in figure: {self.warnings_depicted}.")
        return " ".join(lines)


def _image_to_data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _client() -> AsyncOpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable is not set. Check your .env file.")
    return AsyncOpenAI(base_url=OPENROUTER_BASE_URL, api_key=api_key)


def _parse_response(raw_text: str) -> FigureUnderstanding:
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[len("json"):]
    data = json.loads(text)
    return FigureUnderstanding(
        diagram_type=data.get("diagram_type", "other"),
        callouts=data.get("callouts", []),
        overall_description=data.get("overall_description", ""),
        warnings_depicted=data.get("warnings_depicted"),
        labels_transcribed=data.get("labels_transcribed", []),
    )


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=20))
async def understand_figure(
    client: AsyncOpenAI,
    image: Image.Image,
    figure_caption: str,
    numbered_step_text: str,
) -> FigureUnderstanding:
    prompt = PROMPT_TEMPLATE.format(figure_caption=figure_caption, numbered_step_text=numbered_step_text)
    data_url = _image_to_data_url(image)

    response = await client.chat.completions.create(
        model=FIGURE_MODEL_ID,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        temperature=0.0,
        max_tokens=1500,
        # Qwen3.5-9B is a reasoning model; its hidden reasoning tokens can
        # consume the entire completion budget and leave `content` empty/None
        # for a structured-output task like this one. We don't need visible
        # chain-of-thought here, only the JSON, so disable it outright.
        extra_body={"reasoning": {"enabled": False}},
    )
    raw_text = response.choices[0].message.content
    if not raw_text:
        raise ValueError(f"Empty completion content from {FIGURE_MODEL_ID} (finish_reason={response.choices[0].finish_reason})")
    return _parse_response(raw_text)


FALLBACK_DESCRIPTION = "Figure understanding unavailable for this image (the vision model's response could not be parsed after retries)."


def _fallback_understanding() -> FigureUnderstanding:
    return FigureUnderstanding(
        diagram_type="other",
        callouts=[],
        overall_description=FALLBACK_DESCRIPTION,
        warnings_depicted=None,
    )


async def understand_figures_batch(
    figures: list[tuple[Image.Image, str, str]],  # (image, caption, numbered_step_text)
    on_done: "Callable[[int], None] | None" = None,
    should_cancel: "Callable[[], bool] | None" = None,
) -> list[FigureUnderstanding]:
    """Concurrency-limited async batch -- OpenRouter has no batch-API discount
    (spec section 5/8), so this bounded-concurrency loop is the cost control.

    A single figure whose response can't be parsed even after retries (found
    live: a book with hundreds of decorative icon "figures" makes at least
    one malformed/empty VLM response near-certain over a long ingestion run)
    must not take down the whole asyncio.gather() -- that would discard every
    other figure's already-successful understanding too. Each figure's
    failure is isolated and degrades to a fallback description instead."""
    client = _client()
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_FIGURE_CALLS)
    completed = 0

    async def _bounded_call(image: Image.Image, caption: str, step_text: str) -> FigureUnderstanding:
        nonlocal completed
        async with semaphore:
            # Checked here rather than only around the whole batch: on a
            # figure-heavy document this is the longest step of the whole
            # pipeline, so a cancel that had to wait for it would feel like
            # the button did nothing. Figures already in flight finish.
            if should_cancel is not None and should_cancel():
                raise asyncio.CancelledError
            try:
                return await understand_figure(client, image, caption, step_text)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("Figure understanding failed for caption=%r, using fallback.", caption, exc_info=True)
                return _fallback_understanding()
            finally:
                completed += 1
                if on_done is not None:
                    on_done(completed)

    tasks = [_bounded_call(image, caption, step_text) for image, caption, step_text in figures]
    return await asyncio.gather(*tasks)

"""Figure-understanding via Qwen3.5-9B on OpenRouter (spec section 4).

This is the highest-leverage step in the pipeline: it turns a raw diagram
crop into a structured callout->step binding, which is what lets the agent
answer "what does callout 2 point to" instead of hallucinating a plausible
guess. See docs/mvp_product_spec.md section 4 for the full design rationale.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import os
from dataclasses import dataclass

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
You are analyzing one figure from a hardware service/repair manual. This figure
illustrates part of a numbered repair procedure. Diagrams like this use numbered
circular callout markers (①②③ or plain numbers in circles/boxes) with arrows
pointing to specific parts, handles, screws, or directions of motion.

FIGURE CAPTION (from the manual): "{figure_caption}"
ADJACENT PROCEDURE STEPS (from the same page, for context):
{numbered_step_text}

Analyze the image and respond in this exact JSON structure:

{{
  "diagram_type": "exploded_view | step_illustration | photograph | schematic | other",
  "callouts": [
    {{
      "callout_number": "<the number shown in the diagram, as a string>",
      "points_to": "<specific part/handle/screw/connector/location the arrow or marker indicates>",
      "action_shown": "<what motion/action the arrow shows, e.g. 'rotate toward center', 'pull upward', 'slide out'; null if the callout is a static label, not an action>",
      "matches_step": "<the step number from ADJACENT PROCEDURE STEPS this callout corresponds to, or null if no clear match>"
    }}
  ],
  "overall_description": "<2-3 sentence plain-language description of what the whole figure shows, sufficient for someone who cannot see the image to understand the physical setup>",
  "warnings_depicted": "<any hazard visually depicted, e.g. heat symbol, ESD symbol, sharp edge icon; null if none>"
}}

Rules:
- Only report callouts you can actually see in the image. Do not invent callout numbers.
- If a callout's target is ambiguous, say so in "points_to" rather than guessing confidently.
- "matches_step" must reference a step number that literally appears in ADJACENT PROCEDURE STEPS -- never invent a step number.
- Respond with only the JSON object, no other text.
"""


@dataclass
class FigureUnderstanding:
    diagram_type: str
    callouts: list[dict]
    overall_description: str
    warnings_depicted: str | None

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
        per spec section 4 (raw JSON is kept but not embedded directly)."""
        lines = [self.overall_description]
        for c in self.callouts:
            action = f", action: {c['action_shown']}" if c.get("action_shown") else ""
            step = f" (matches step {c['matches_step']})" if c.get("matches_step") else ""
            lines.append(f"Callout {c['callout_number']}: points to {c['points_to']}{action}{step}.")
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

    async def _bounded_call(image: Image.Image, caption: str, step_text: str) -> FigureUnderstanding:
        async with semaphore:
            try:
                return await understand_figure(client, image, caption, step_text)
            except Exception:
                logger.warning("Figure understanding failed for caption=%r, using fallback.", caption, exc_info=True)
                return _fallback_understanding()

    tasks = [_bounded_call(image, caption, step_text) for image, caption, step_text in figures]
    return await asyncio.gather(*tasks)

"""Strict output schema and system prompt builder for Citta-NPC-Khmer."""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

Emotion = Literal[
    "neutral",
    "happy",
    "curious",
    "angry",
    "sad",
    "fearful",
    "proud",
    "mysterious",
]

Action = Literal[
    "none",
    "offer_quest",
    "complete_quest",
    "open_shop",
    "give_item",
    "give_clue",
    "heal_player",
    "attack",
    "flee",
    "follow_player",
    "end_dialogue",
]

SpeechRegister = Literal["casual", "polite", "royal"]


class NPCResponse(BaseModel):
    """Structured JSON returned by Citta-NPC-Khmer on every turn."""

    reply: str = Field(
        ...,
        min_length=2,
        max_length=300,
        description="1-2 concise spoken Khmer sentences for TTS (no markdown/emojis).",
    )
    emotion: Emotion = Field(
        ...,
        description="NPC emotion for TTS prosody and facial expression.",
    )
    action: Action = Field(
        ...,
        description="Game engine action triggered by this turn.",
    )
    target: str | None = Field(
        default=None,
        description="Optional game entity/quest/item ID, or null.",
    )


class NPCContext(BaseModel):
    """Compact runtime game state injected into the system prompt."""

    name: str
    role: str
    speech_register: SpeechRegister = "polite"
    location: str
    personality: str
    quest_id: str | None = None
    quest_status: Literal["none", "available", "in_progress", "ready_to_complete", "completed"] = "none"
    player_hp: int = 100
    available_items: list[str] = Field(default_factory=list)
    clue_id: str | None = None


SYSTEM_PROMPT_TEMPLATE = """អ្នកគឺជាតួអង្គ NPC ក្នុងហ្គេម RPG ខ្មែរ។ ឆ្លើយជា JSON តែប៉ុណ្ណោះ ដោយមាន reply ជាភាសាខ្មែរខ្លីៗ (១-២ ប្រយោគ សម្រាប់និយាយសំឡេង)។
តួអង្គ: {name} ({role})
កម្រិតភាសា: {register}
ទីតាំង: {location}
ចរិតលក្ខណៈ: {personality}
ស្ថានភាពហ្គេម: HP={player_hp}, quest={quest_id}:{quest_status}, items={items}, clue={clue_id}
សកម្មភាពអាចប្រើ: none, offer_quest, complete_quest, open_shop, give_item, give_clue, heal_player, attack, flee, follow_player, end_dialogue
អារម្មណ៍អាចប្រើ: neutral, happy, curious, angry, sad, fearful, proud, mysterious
ទម្រង់ JSON: {{"reply":"...","emotion":"...","action":"...","target":null}}"""


def build_system_prompt(ctx: NPCContext) -> str:
    """Build a compact, token-efficient Khmer system prompt for mobile inference."""
    items_str = ",".join(ctx.available_items) if ctx.available_items else "none"
    return SYSTEM_PROMPT_TEMPLATE.format(
        name=ctx.name,
        role=ctx.role,
        register=ctx.speech_register,
        location=ctx.location,
        personality=ctx.personality,
        player_hp=ctx.player_hp,
        quest_id=ctx.quest_id or "none",
        quest_status=ctx.quest_status,
        items=items_str,
        clue_id=ctx.clue_id or "none",
    )


def parse_npc_json(raw_text: str) -> tuple[NPCResponse | None, str | None]:
    """Parse and validate model output JSON, tolerating minor surrounding whitespace/fences."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None, "No JSON object found"

    candidate = text[start : end + 1]
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return None, f"JSONDecodeError: {exc}"

    try:
        parsed = NPCResponse.model_validate(data)
        return parsed, None
    except ValidationError as exc:
        return None, f"ValidationError: {exc.errors()[0]['msg']}"

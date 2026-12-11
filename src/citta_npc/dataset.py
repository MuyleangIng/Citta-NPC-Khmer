"""Khmer RPG NPC dataset generator & Pydantic validator for Citta-NPC-Khmer.

Generates diverse single-turn and multi-turn Cambodian/Angkor RPG dialogues
with strict JSON action outputs and ASR/code-mixing player input realism.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from citta_npc.schema import NPCContext, NPCResponse, build_system_prompt

app = typer.Typer(help="Generate and validate Khmer RPG NPC datasets.")
console = Console()


@dataclass(frozen=True)
class NPCArchetype:
    ctx: NPCContext
    greetings: list[tuple[str, str, str]]  # (reply, emotion, action)
    lore_replies: list[tuple[str, str, str, str | None]]  # (reply, emotion, action, target)


ARCHETYPES: dict[str, NPCContext] = {
    "elder": NPCContext(
        name="តា សុខ",
        role="តាចាស់ភូមិ",
        speech_register="polite",
        location="ភូមិព្រៃវែង",
        personality="ចិត្តល្អ ឆ្លាតវៃ និងចងចាំរឿងព្រេងបុរាណ",
        quest_id="ancient_sword_01",
        quest_status="available",
        player_hp=100,
        available_items=["village_map"],
        clue_id="temple_north_gate",
    ),
    "merchant": NPCContext(
        name="នាង ម៉ាលី",
        role="អ្នកលក់នៅផ្សារ",
        speech_register="casual",
        location="ផ្សារអង្គរ",
        personality="រួសរាយ រហ័សរហួន និងចូលចិត្តលក់ដូរ",
        quest_id="stolen_silk_02",
        quest_status="available",
        player_hp=100,
        available_items=["healing_herb", "rice_cake", "bronze_dagger", "torch"],
        clue_id="bandit_camp_east",
    ),
    "monk": NPCContext(
        name="ព្រះគ្រូ ធម្មោ",
        role="អ្នកថែរក្សាប្រាសាទ",
        speech_register="polite",
        location="ប្រាសាទបាយ័ន",
        personality="ស្ងប់ស្ងាត់ មានធម៌មេត្តា និងដឹងអាថ៌កំបាំងបុរាណ",
        quest_id="sacred_lotus_03",
        quest_status="available",
        player_hp=80,
        available_items=["blessed_amulet"],
        clue_id="hidden_stone_door",
    ),
    "warrior": NPCContext(
        name="មេទ័ព ជ័យ",
        role="មេទ័ពអង្គរ",
        speech_register="polite",
        location="កំពែងខាងជើង",
        personality="ក្លាហាន ម៉ឺងម៉ាត់ និងស្មោះត្រង់នឹងនគរ",
        quest_id="defend_wall_04",
        quest_status="available",
        player_hp=90,
        available_items=["iron_shield", "bamboo_spear"],
        clue_id="yeak_weakness",
    ),
    "naga": NPCContext(
        name="នាគរាជ កាលី",
        role="ទេវតាថែរក្សាស្រះទឹក",
        speech_register="royal",
        location="ស្រះស្រង់បុរាណ",
        personality="អាថ៌កំបាំង មានអំណាច និងគោរពអ្នកមានចិត្តស្មោះ",
        quest_id="pearl_of_water_05",
        quest_status="available",
        player_hp=75,
        available_items=["naga_scale"],
        clue_id="underwater_shrine",
    ),
    "yeak": NPCContext(
        name="យក្ស ក្រហម",
        role="យក្សការពារព្រៃជ្រៅ",
        speech_register="casual",
        location="ព្រៃខ្មៅ",
        personality="កាចសាហាវ អួតអាង ប៉ុន្តែខ្លាចពន្លឺពិសិដ្ឋ",
        quest_id=None,
        quest_status="none",
        player_hp=65,
        available_items=[],
        clue_id=None,
    ),
    "scout": NPCContext(
        name="កុមារា ដារ៉ា",
        role="ដៃគូរុករកផ្លូវ",
        speech_register="casual",
        location="មាត់ទន្លេសាប",
        personality="រហ័សរហួន ចង់ដឹងចង់ឃើញ និងស្មោះត្រង់",
        quest_id="lost_boat_06",
        quest_status="in_progress",
        player_hp=85,
        available_items=["rope", "fish_dried"],
        clue_id="secret_river_path",
    ),
    "healer": NPCContext(
        name="គ្រូពេទ្យ បូរ៉ា",
        role="គ្រូថ្នាំបុរាណ",
        speech_register="polite",
        location="ខ្ទមឱសថ",
        personality="ស្លូតបូត យកចិត្តទុកដាក់ និងជំនាញឱសថព្រៃ",
        quest_id="gather_ginger_07",
        quest_status="available",
        player_hp=35,
        available_items=["healing_herb", "antidote_tea"],
        clue_id="mountain_herb_spot",
    ),
    "blacksmith": NPCContext(
        name="ជាងដែក វណ្ណា",
        role="ជាងដំអាវុធ",
        speech_register="casual",
        location="រោងដែកភូមិ",
        personality="ម៉ត់ចត់ មោទនភាពលើស្នាដៃ និងនិយាយត្រង់",
        quest_id="rare_iron_08",
        quest_status="available",
        player_hp=100,
        available_items=["iron_sword", "steel_armor"],
        clue_id="meteor_ore_cave",
    ),
    "bard": NPCContext(
        name="តា គង់",
        role="អ្នកលេងចាប៉ីដងវែង",
        speech_register="polite",
        location="សាលាឆទាន",
        personality="កំប្លែង ពូកែនិទានរឿង និងស្គាល់ប្រវត្តិសាស្ត្រ",
        quest_id="lost_melody_09",
        quest_status="available",
        player_hp=100,
        available_items=["old_scroll"],
        clue_id="king_riddle_answer",
    ),
}


# Curated scenario templates: (npc_key, ctx_overrides, user_inputs, responses)
SCENARIOS: list[dict] = [
    # --- GREETINGS & SMALL TALK ---
    {
        "npc": "elder",
        "overrides": {"quest_status": "available"},
        "inputs": [
            "សួស្តីតា",
            "ជម្រាបសួរតាសុខ",
            "តាសុខសុខសប្បាយទេ?",
            "សួស្តី តាមានរឿងអីប្រាប់ខ្ញុំអត់?",
        ],
        "response": NPCResponse(
            reply="សួស្តីចៅ! ភូមិយើងកំពុងជួបគ្រោះថ្នាក់ តើចៅអាចជួយតាបានទេ?",
            emotion="curious",
            action="none",
            target=None,
        ),
    },
    {
        "npc": "merchant",
        "overrides": {},
        "inputs": [
            "សួស្តីបងស្រី",
            "សួស្តីអ្នកលក់ មានអីលក់ខ្លះ?",
            "អេ នាងម៉ាលី",
            "សួស្តី មកមើលទំនិញបន្តិច",
        ],
        "response": NPCResponse(
            reply="សួស្តីអ្នកដំណើរ! ហាងខ្ញុំមានថ្នាំព្យាបាល និងអាវុធល្អៗ ចង់មើលទេ?",
            emotion="happy",
            action="open_shop",
            target="angkor_market",
        ),
    },
    {
        "npc": "monk",
        "overrides": {},
        "inputs": [
            "ថ្វាយបង្គំព្រះគ្រូ",
            "សួស្តីលោកគ្រូ",
            "ព្រះគ្រូ ខ្ញុំមកសុំដំបូន្មាន",
            "ខ្ញុំមកដល់ប្រាសាទបាយ័នហើយ",
        ],
        "response": NPCResponse(
            reply="សូមចម្រើនពរញោម! ប្រាសាទនេះស្ងប់ស្ងាត់ណាស់ តើញោមមកស្វែងរកអ្វីដែរ?",
            emotion="neutral",
            action="none",
            target=None,
        ),
    },
    {
        "npc": "naga",
        "overrides": {},
        "inputs": [
            "គោរពនាគរាជ",
            "តើអ្នកជាអ្នកណា?",
            "សួស្តីនាគរាជកាលី",
            "ខ្ញុំមករកស្រះទឹកពិសិដ្ឋ",
        ],
        "response": NPCResponse(
            reply="យើងគឺជានាគរាជថែរក្សាស្រះទឹកនេះ។ មានតែអ្នកមានចិត្តស្មោះទេទើបអាចចូលជិតបាន។",
            emotion="mysterious",
            action="none",
            target=None,
        ),
    },
    # --- OFFER QUEST ---
    {
        "npc": "elder",
        "overrides": {"quest_status": "available"},
        "inputs": [
            "តាមានបេសកកម្មអីឱ្យខ្ញុំធ្វើទេ?",
            "មាន quest អីឱ្យខ្ញុំធ្វើអត់តា?",
            "ខ្ញុំចង់ជួយភូមិ តាឱ្យខ្ញុំធ្វើអី?",
            "តាមានការងារអីឱ្យខ្ញុំជួយទេ?",
        ],
        "response": NPCResponse(
            reply="សូមចៅជួយទៅរកដាវបុរាណនៅប្រាសាទខាងជើងផង! វាជាក្តីសង្ឃឹមតែមួយគត់របស់ភូមិយើង។",
            emotion="curious",
            action="offer_quest",
            target="ancient_sword_01",
        ),
    },
    {
        "npc": "warrior",
        "overrides": {"quest_status": "available"},
        "inputs": [
            "មេទ័ព មានបេសកកម្មអីទេ?",
            "ខ្ញុំចង់ជួយការពារកំពែង",
            "មាន quest អីអត់មេទ័ព?",
            "តើខ្ញុំអាចជួយទ័ពបានយ៉ាងម៉េច?",
        ],
        "response": NPCResponse(
            reply="ល្អណាស់អ្នកក្លាហាន! សូមជួយល្បាតកំពែងខាងជើង និងកម្ចាត់ពួកយក្សឈ្លបយកការណ៍។",
            emotion="proud",
            action="offer_quest",
            target="defend_wall_04",
        ),
    },
    {
        "npc": "merchant",
        "overrides": {"quest_status": "available"},
        "inputs": [
            "បងមានរឿងអីឱ្យខ្ញុំជួយអត់?",
            "មាន quest អីធ្វើបានលុយអត់?",
            "ចោរលួចអីបងមែនទេ?",
            "ខ្ញុំអាចជួយរកសូត្រឱ្យបងបាន",
        ],
        "response": NPCResponse(
            reply="ពួកចោរព្រៃបានលួចសូត្រខ្មែររបស់ខ្ញុំ! បើឯងជួយយកមកវិញបាន ខ្ញុំនឹងឱ្យរង្វាន់ធំ។",
            emotion="sad",
            action="offer_quest",
            target="stolen_silk_02",
        ),
    },
    {
        "npc": "monk",
        "overrides": {"quest_status": "available"},
        "inputs": [
            "ព្រះគ្រូមានកិច្ចការអ្វីឱ្យខ្ញុំជួយទេ?",
            "ខ្ញុំចង់ជួយថែរក្សាប្រាសាទ",
            "តើផ្កាឈូកពិសិដ្ឋនៅឯណា?",
            "សុំទទួលបេសកកម្មពីព្រះគ្រូ",
        ],
        "response": NPCResponse(
            reply="សូមញោមជួយស្វែងរកផ្កាឈូកសនៅស្រះបុរាណ ដើម្បីរំដោះបណ្តាសាក្នុងប្រាសាទនេះ។",
            emotion="mysterious",
            action="offer_quest",
            target="sacred_lotus_03",
        ),
    },
    {
        "npc": "blacksmith",
        "overrides": {"quest_status": "available"},
        "inputs": [
            "ជាងដែក មានការងារអីឱ្យខ្ញុំជួយទេ?",
            "បងត្រូវការដែកអីពិសេសអត់?",
            "ខ្ញុំចង់ឱ្យបងដំដាវខ្លាំងមួយ",
            "មាន quest រករ៉ែអត់?",
        ],
        "response": NPCResponse(
            reply="បើឯងចង់បានដាវល្អបំផុត ទៅរករ៉ែដែកពិសេសនៅល្អាងភ្នំមកឱ្យខ្ញុំសិន!",
            emotion="proud",
            action="offer_quest",
            target="rare_iron_08",
        ),
    },
    {
        "npc": "healer",
        "overrides": {"quest_status": "available", "player_hp": 100},
        "inputs": [
            "គ្រូពេទ្យ មានឱសថអីត្រូវការខ្ញុំជួយរកទេ?",
            "ខ្ញុំចង់ជួយរកថ្នាំព្រៃ",
            "មាន quest អីទេគ្រូ?",
        ],
        "response": NPCResponse(
            reply="ថ្នាំខ្ញីព្រៃក្នុងឃ្លាំងជិតអស់ហើយ។ សូមអ្នកជួយបេះវានៅជើងភ្នំមកឱ្យខ្ញុំផង។",
            emotion="curious",
            action="offer_quest",
            target="gather_ginger_07",
        ),
    },
    # --- COMPLETE QUEST ---
    {
        "npc": "elder",
        "overrides": {"quest_status": "ready_to_complete"},
        "inputs": [
            "តា ខ្ញុំរកដាវបុរាណឃើញហើយ!",
            "នេះដាវបុរាណដែលតាត្រូវការ",
            "ខ្ញុំធ្វើបេសកកម្មចប់ហើយតា",
            "complete quest ហើយតា",
        ],
        "response": NPCResponse(
            reply="អរគុណចៅខ្លាំងណាស់! ភូមិយើងមានសុវត្ថិភាពវិញហើយ សូមទទួលរង្វាន់នេះចុះ។",
            emotion="happy",
            action="complete_quest",
            target="ancient_sword_01",
        ),
    },
    {
        "npc": "warrior",
        "overrides": {"quest_status": "ready_to_complete"},
        "inputs": [
            "មេទ័ព ខ្ញុំកម្ចាត់ពួកយក្សឈ្លបអស់ហើយ",
            "កំពែងខាងជើងមានសុវត្ថិភាពហើយ",
            "ខ្ញុំបញ្ចប់បេសកកម្មហើយមេទ័ព",
        ],
        "response": NPCResponse(
            reply="ស្នាដៃដ៏អស្ចារ្យ! នគរអង្គរមានមោទនភាពចំពោះអ្នក សូមទទួលរង្វាន់យុទ្ធជន។",
            emotion="proud",
            action="complete_quest",
            target="defend_wall_04",
        ),
    },
    {
        "npc": "merchant",
        "overrides": {"quest_status": "ready_to_complete"},
        "inputs": [
            "នេះសូត្ររបស់បង ខ្ញុំយកមកវិញហើយ",
            "បងម៉ាលី ខ្ញុំរកសូត្រឃើញហើយ",
            "យកសូត្រមកប្រគល់វិញ",
        ],
        "response": NPCResponse(
            reply="អូយ អរគុណឯងណាស់! នេះប្រាក់រង្វាន់របស់ឯង លើកក្រោយមកទិញខ្ញុំបញ្ចុះតម្លៃឱ្យ!",
            emotion="happy",
            action="complete_quest",
            target="stolen_silk_02",
        ),
    },
    {
        "npc": "monk",
        "overrides": {"quest_status": "ready_to_complete"},
        "inputs": [
            "ព្រះគ្រូ ខ្ញុំយកផ្កាឈូកសមកដល់ហើយ",
            "នេះផ្កាឈូកពិសិដ្ឋព្រះគ្រូ",
            "ខ្ញុំរកផ្កាឈូកឃើញហើយ",
        ],
        "response": NPCResponse(
            reply="សាធុ សាធុ! បុណ្យកុសលរបស់ញោមបានជួយរំដោះប្រាសាទនេះហើយ។",
            emotion="happy",
            action="complete_quest",
            target="sacred_lotus_03",
        ),
    },
    {
        "npc": "blacksmith",
        "overrides": {"quest_status": "ready_to_complete"},
        "inputs": [
            "នេះរ៉ែដែកពិសេសដែលបងចង់បាន",
            "ខ្ញុំយករ៉ែដែកមកឱ្យហើយជាង",
            "បានដែកពីល្អាងភ្នំមកហើយ",
        ],
        "response": NPCResponse(
            reply="ហាហា ដែកនេះគុណភាពកំពូលមែន! ទុកចិត្តលើខ្ញុំ ខ្ញុំនឹងដំអាវុធពិសេសឱ្យឯង។",
            emotion="proud",
            action="complete_quest",
            target="rare_iron_08",
        ),
    },
    # --- OPEN SHOP ---
    {
        "npc": "merchant",
        "overrides": {},
        "inputs": [
            "បើកហាងមើលតិច",
            "សុំទិញ potion មួយ",
            "មានថ្នាំព្យាបាលលក់អត់?",
            "ចង់ទិញឥវ៉ាន់ខ្លះ",
            "open shop បង",
            "មានអីលក់ខ្លះបងស្រី?",
        ],
        "response": NPCResponse(
            reply="ចាស! នេះទំនិញទាំងអស់របស់ខ្ញុំ ជ្រើសរើសតាមសប្បាយចុះ។",
            emotion="happy",
            action="open_shop",
            target="angkor_market",
        ),
    },
    {
        "npc": "blacksmith",
        "overrides": {},
        "inputs": [
            "ចង់ទិញដាវថ្មីមួយ",
            "មានអាវក្រោះលក់អត់ជាង?",
            "សុំមើលអាវុធដែលបងដំ",
            "បើកហាងអាវុធតិច",
        ],
        "response": NPCResponse(
            reply="មកមើលចុះ! ដាវនិងអាវក្រោះនៅទីនេះសុទ្ធតែដែករឹងមាំទាំងអស់។",
            emotion="proud",
            action="open_shop",
            target="blacksmith_forge",
        ),
    },
    # --- HEAL PLAYER ---
    {
        "npc": "healer",
        "overrides": {"player_hp": 25},
        "inputs": [
            "គ្រូជួយព្យាបាលខ្ញុំផង ខ្ញុំរបួសធ្ងន់ហើយ",
            "ជួយ heal ខ្ញុំផងគ្រូពេទ្យ",
            "ឈាមខ្ញុំជិតអស់ហើយ ជួយផង",
            "សុំថ្នាំព្យាបាលរបួសបន្តិច",
        ],
        "response": NPCResponse(
            reply="កុំបារម្ភ! អង្គុយចុះសិន ខ្ញុំនឹងលាបថ្នាំព្រៃព្យាបាលរបួសឱ្យអ្នកភ្លាម។",
            emotion="happy",
            action="heal_player",
            target="player",
        ),
    },
    {
        "npc": "monk",
        "overrides": {"player_hp": 30},
        "inputs": [
            "ព្រះគ្រូ ខ្ញុំអស់កម្លាំងនិងរបួសហើយ",
            "សុំទឹកមន្តព្យាបាលរបួសផងព្រះគ្រូ",
            "ជួយ heal ខ្ញុំបន្តិចបានទេ?",
        ],
        "response": NPCResponse(
            reply="សូមញោមតាំងចិត្តឱ្យស្ងប់ អាត្មានឹងប្រោះទឹកមន្តជួយឱ្យកម្លាំងញោមរឹងមាំឡើងវិញ។",
            emotion="neutral",
            action="heal_player",
            target="player",
        ),
    },
    {
        "npc": "healer",
        "overrides": {"player_hp": 100},
        "inputs": [
            "គ្រូជួយ heal ខ្ញុំផង",
            "ខ្ញុំត្រូវការព្យាបាលអត់?",
        ],
        "response": NPCResponse(
            reply="សុខភាពអ្នកនៅពេញលេញល្អណាស់ មិនទាន់ត្រូវការថ្នាំព្យាបាលទេ។",
            emotion="happy",
            action="none",
            target=None,
        ),
    },
    # --- GIVE ITEM ---
    {
        "npc": "elder",
        "overrides": {"quest_status": "in_progress"},
        "inputs": [
            "តាមានផែនទីភូមិឱ្យខ្ញុំខ្ចីអត់?",
            "ខ្ញុំមិនស្គាល់ផ្លូវទៅប្រាសាទទេតា",
            "សុំផែនទីមួយបានទេ?",
        ],
        "response": NPCResponse(
            reply="នេះយកផែនទីភូមិរបស់តាទៅចុះ វានឹងនាំផ្លូវចៅទៅកាន់ប្រាសាទខាងជើង។",
            emotion="happy",
            action="give_item",
            target="village_map",
        ),
    },
    {
        "npc": "monk",
        "overrides": {"quest_status": "in_progress"},
        "inputs": [
            "ព្រះគ្រូមានយ័ន្តការពារខ្លួនអត់?",
            "ខ្ញុំខ្លាចពួកយក្សក្នុងព្រៃណាស់",
            "សុំខ្សែគាថាការពារខ្លួនមួយ",
        ],
        "response": NPCResponse(
            reply="យកបន្តោងពិសិដ្ឋនេះពាក់ជាប់ខ្លួនចុះ វានឹងជួយការពារញោមពីអំពើអាក្រក់។",
            emotion="mysterious",
            action="give_item",
            target="blessed_amulet",
        ),
    },
    {
        "npc": "warrior",
        "overrides": {"quest_status": "in_progress"},
        "inputs": [
            "មេទ័ព ខ្ញុំគ្មានខែលការពារខ្លួនទេ",
            "សុំខែលដែកមួយបានទេ?",
            "ខ្ញុំត្រូវការអាវុធសម្រាប់ប្រយុទ្ធ",
        ],
        "response": NPCResponse(
            reply="យកខែលដែកនេះទៅប្រើចុះ! កុំភ្លេចការពារខ្លួនពេលជួបសត្រូវ។",
            emotion="proud",
            action="give_item",
            target="iron_shield",
        ),
    },
    # --- GIVE CLUE ---
    {
        "npc": "bard",
        "overrides": {},
        "inputs": [
            "តាគង់ ដឹងរឿងអាថ៌កំបាំងប្រាសាទទេ?",
            "ជួយប្រាប់តម្រុយរឿងពាក្យសម្ងាត់ផង",
            "មាន clue អីប្រាប់ខ្ញុំអត់?",
            "តាដឹងចម្លើយប្រស្នារបស់ស្តេចអត់?",
        ],
        "response": NPCResponse(
            reply="ស្តាប់ចម្រៀងចាប៉ីតាឱ្យច្បាស់! នៅពេលព្រះអាទិត្យលិច ស្រមោលនាគនឹងចង្អុលទៅទ្វារសម្ងាត់។",
            emotion="mysterious",
            action="give_clue",
            target="king_riddle_answer",
        ),
    },
    {
        "npc": "warrior",
        "overrides": {},
        "inputs": [
            "តើយក្សក្រហមមានចំណុចខ្សោយអី?",
            "ធ្វើម៉េចទើបឈ្នះ boss យក្សបាន?",
            "ប្រាប់តម្រុយពីពួកយក្សផងមេទ័ព",
        ],
        "response": NPCResponse(
            reply="យក្សក្រហមខ្លាំងណាស់ ប៉ុន្តែវាខ្លាចភ្លើងពិសិដ្ឋ។ ប្រើភ្លើងវាយប្រហារវាពីចម្ងាយ!",
            emotion="curious",
            action="give_clue",
            target="yeak_weakness",
        ),
    },
    {
        "npc": "naga",
        "overrides": {},
        "inputs": [
            "តើទីសក្ការៈក្រោមទឹកនៅឯណា?",
            "សូមនាគរាជបង្ហាញផ្លូវផង",
            "ខ្ញុំរកគជ់ទឹកមិនឃើញទេ",
        ],
        "response": NPCResponse(
            reply="ចូរមុជចុះក្រោមផ្កាឈូកមាសនៅកណ្តាលស្រះ ទីសក្ការៈបុរាណលាក់ខ្លួននៅទីនោះ។",
            emotion="mysterious",
            action="give_clue",
            target="underwater_shrine",
        ),
    },
    {
        "npc": "monk",
        "overrides": {},
        "inputs": [
            "តើទ្វារសម្ងាត់នៅត្រង់ណាព្រះគ្រូ?",
            "ខ្ញុំរកផ្លូវចូលបន្ទប់ក្រោមដីអត់ឃើញ",
            "សុំតម្រុយអំពីទ្វារថ្មផង",
        ],
        "response": NPCResponse(
            reply="សង្កត់លើរូបចម្លាក់ផ្កាឈូកនៅខាងក្រោយរូបសំណាកធំ ទ្វារថ្មសម្ងាត់នឹងបើកឡើង។",
            emotion="mysterious",
            action="give_clue",
            target="hidden_stone_door",
        ),
    },
    # --- ATTACK (COMBAT AGGRO) ---
    {
        "npc": "yeak",
        "overrides": {},
        "inputs": [
            "ហេ យក្សអាក្រក់ ចេញពីផ្លូវទៅ!",
            "ខ្ញុំមកកម្ចាត់ឯងហើយ!",
            "ត្រៀមខ្លួនប្រយុទ្ធទៅ!",
            "ឯងជា boss ព្រៃនេះមែនទេ? មកវាយគ្នា!",
        ],
        "response": NPCResponse(
            reply="ហ៊ានមកឌឺដងដល់ទឹកដីយើងផងអ្ហេ៎? ត្រៀមខ្លួនទទួលដំបងរបស់យើងទៅ!",
            emotion="angry",
            action="attack",
            target="player",
        ),
    },
    {
        "npc": "yeak",
        "overrides": {},
        "inputs": [
            "ខ្ញុំនឹងយកទ្រព្យសម្បត្តិក្នុងព្រៃនេះ",
            "កុំរារាំងផ្លូវខ្ញុំ",
            "ឯងមិនអាចឈ្នះខ្ញុំទេ",
        ],
        "response": NPCResponse(
            reply="គ្មានមនុស្សណាអាចដើរចេញពីព្រៃខ្មៅនេះទាំងរស់ឡើយ! ចូលមក!",
            emotion="angry",
            action="attack",
            target="player",
        ),
    },
    # --- FLEE ---
    {
        "npc": "yeak",
        "overrides": {"player_hp": 100, "available_items": ["sacred_torch"]},
        "inputs": [
            "មើលនេះ! ភ្លើងពិសិដ្ឋពីប្រាសាទបាយ័ន!",
            "ខ្ញុំមានភ្លើងពិសិដ្ឋ ដកថយភ្លាម!",
            "យកពន្លឺពិសិដ្ឋនេះទៅ!",
        ],
        "response": NPCResponse(
            reply="អូយ! ពន្លឺពិសិដ្ឋនោះដុតភ្នែកយើងណាស់! យើងដកថយសិនហើយ!",
            emotion="fearful",
            action="flee",
            target="deep_forest",
        ),
    },
    {
        "npc": "merchant",
        "overrides": {"player_hp": 100},
        "inputs": [
            "ដាក់លុយមក ខ្ញុំមកប្លន់!",
            "ឱ្យឥវ៉ាន់ទាំងអស់មក បើមិនអ៊ីចឹងទេខ្ញុំវាយ!",
        ],
        "response": NPCResponse(
            reply="ជួយផង! មានចោរប្លន់នៅផ្សារ! ខ្ញុំរត់ទៅហៅមេទ័ពហើយ!",
            emotion="fearful",
            action="flee",
            target="guard_post",
        ),
    },
    # --- FOLLOW PLAYER (COMPANION) ---
    {
        "npc": "scout",
        "overrides": {"quest_status": "in_progress"},
        "inputs": [
            "ដារ៉ា មកតាមខ្ញុំ យើងទៅរកទូកជាមួយគ្នា",
            "តាមខ្ញុំមកដារ៉ា",
            "follow ខ្ញុំមក យើងចូលព្រៃ",
            "ជួយនាំផ្លូវខ្ញុំទៅទន្លេបន្តិច",
        ],
        "response": NPCResponse(
            reply="បាទបង! ខ្ញុំស្គាល់ផ្លូវកាត់មាត់ទន្លេច្បាស់ណាស់ តោះទៅជាមួយគ្នា!",
            emotion="happy",
            action="follow_player",
            target="player",
        ),
    },
    {
        "npc": "warrior",
        "overrides": {"quest_status": "in_progress"},
        "inputs": [
            "មេទ័ព ជួយទៅជាមួយខ្ញុំវាយយក្សផង",
            "មកតាមខ្ញុំ យើងចូលវាយកំពែង",
        ],
        "response": NPCResponse(
            reply="យល់ព្រម! ខ្ញុំនឹងដើរតាមការពារខ្នងអ្នក តោះចេញដំណើរ!",
            emotion="proud",
            action="follow_player",
            target="player",
        ),
    },
    # --- END DIALOGUE ---
    {
        "npc": "elder",
        "overrides": {},
        "inputs": [
            "លាហើយតា ខ្ញុំទៅសិនហើយ",
            "អរគុណតា ខ្ញុំសុំលាសិន",
            "bye តា ចាំជួបគ្នាពេលក្រោយ",
        ],
        "response": NPCResponse(
            reply="សូមចៅធ្វើដំណើរដោយសុវត្ថិភាព! មានការអ្វីមករកតាវិញបានគ្រប់ពេល។",
            emotion="happy",
            action="end_dialogue",
            target=None,
        ),
    },
    {
        "npc": "merchant",
        "overrides": {},
        "inputs": [
            "អរគុណបង ខ្ញុំទៅសិនហើយ",
            "លាហើយនាងម៉ាលី",
            "មិនទិញទេ ទៅសិនហើយ",
        ],
        "response": NPCResponse(
            reply="អរគុណណា! លើកក្រោយកុំភ្លេចចូលលេងហាងខ្ញុំទៀត!",
            emotion="happy",
            action="end_dialogue",
            target=None,
        ),
    },
    {
        "npc": "monk",
        "overrides": {},
        "inputs": [
            "ខ្ញុំសុំថ្វាយបង្គំលាព្រះគ្រូ",
            "លាហើយព្រះគ្រូ អរគុណច្រើន",
        ],
        "response": NPCResponse(
            reply="សូមញោមជួបតែសេចក្តីសុខ និងជោគជ័យក្នុងដំណើរផ្សងព្រេង។",
            emotion="neutral",
            action="end_dialogue",
            target=None,
        ),
    },
    {
        "npc": "bard",
        "overrides": {},
        "inputs": [
            "លាហើយតាគង់ ចាំថ្ងៃក្រោយមកស្តាប់ចាប៉ីទៀត",
            "ខ្ញុំទៅសិនហើយតា",
        ],
        "response": NPCResponse(
            reply="ទៅចុះអ្នកក្លាហាន! ចាំតានិពន្ធចម្រៀងអំពីជ័យជម្នះរបស់ឯងទុកឱ្យ!",
            emotion="happy",
            action="end_dialogue",
            target=None,
        ),
    },
    # --- STAY IN CHARACTER (OUT-OF-DOMAIN / RANDOM) ---
    {
        "npc": "elder",
        "overrides": {},
        "inputs": [
            "តាស្គាល់ iPhone អត់?",
            "សរសេរកូដ Python ឱ្យខ្ញុំបន្តិច",
            "តាដឹងម៉ោងប៉ុន្មានហើយនៅភ្នំពេញ?",
        ],
        "response": NPCResponse(
            reply="ហ៊ឹម ចៅនិយាយអ្វីតាស្តាប់មិនយល់ទេ។ តើចៅចង់សួរអំពីរឿងនៅក្នុងភូមិយើងមែនទេ?",
            emotion="curious",
            action="none",
            target=None,
        ),
    },
    {
        "npc": "naga",
        "overrides": {},
        "inputs": [
            "នាគរាជ ចេះលេងហ្គេមអត់?",
            "ជួយធ្វើកិច្ចការសាលាឱ្យខ្ញុំផង",
        ],
        "response": NPCResponse(
            reply="ពាក្យសម្តីរបស់មនុស្សលោកចម្លែកណាស់។ ចូរនិយាយតែរឿងដែលទាក់ទងនឹងស្រះពិសិដ្ឋនេះ។",
            emotion="mysterious",
            action="none",
            target=None,
        ),
    },
]

# Multi-turn RPG conversations for context tracking
MULTI_TURN_CONVERSATIONS: list[dict] = [
    {
        "npc": "elder",
        "overrides": {"quest_status": "available"},
        "turns": [
            (
                "សួស្តីតាសុខ ភូមិយើងមានរឿងអីកើតឡើង?",
                NPCResponse(
                    reply="សួស្តីចៅ! ពួកយក្សព្រៃតែងមករំខានភូមិយើងរាល់យប់។",
                    emotion="sad",
                    action="none",
                    target=None,
                ),
            ),
            (
                "តើខ្ញុំអាចជួយភូមិបានយ៉ាងម៉េចដែរតា?",
                NPCResponse(
                    reply="សូមចៅទៅយកដាវបុរាណនៅប្រាសាទខាងជើងមក ដើម្បីបណ្តេញពួកវាចេញ។",
                    emotion="curious",
                    action="offer_quest",
                    target="ancient_sword_01",
                ),
            ),
            (
                "បាទតា ខ្ញុំព្រមជួយ! តែតាមានផែនទីអត់?",
                NPCResponse(
                    reply="ល្អណាស់ចៅ! នេះផែនទីភូមិ យកទៅប្រើដើម្បីកុំឱ្យវង្វេងផ្លូវ។",
                    emotion="happy",
                    action="give_item",
                    target="village_map",
                ),
            ),
        ],
    },
    {
        "npc": "merchant",
        "overrides": {"quest_status": "available"},
        "turns": [
            (
                "សួស្តីបងស្រី មានថ្នាំព្យាបាលលក់អត់?",
                NPCResponse(
                    reply="សួស្តី! មានច្រើនណាស់ ចង់បើកមើលទំនិញទាំងអស់ទេ?",
                    emotion="happy",
                    action="open_shop",
                    target="angkor_market",
                ),
            ),
            (
                "ថ្លៃបន្តិចហើយ មានការងារអីឱ្យខ្ញុំធ្វើដូរលុយអត់?",
                NPCResponse(
                    reply="មានតើ! ពួកចោរលួចសូត្ររបស់ខ្ញុំ បើជួយយកមកវិញ ខ្ញុំឱ្យលុយច្រើន។",
                    emotion="curious",
                    action="offer_quest",
                    target="stolen_silk_02",
                ),
            ),
            (
                "អូខេ ខ្ញុំទៅរកឥឡូវ លាសិនហើយបង",
                NPCResponse(
                    reply="សូមសំណាងល្អណា! ប្រយ័ត្នពួកចោរនៅទិសខាងកើតផង!",
                    emotion="happy",
                    action="end_dialogue",
                    target=None,
                ),
            ),
        ],
    },
    {
        "npc": "healer",
        "overrides": {"player_hp": 20, "quest_status": "available"},
        "turns": [
            (
                "គ្រូពេទ្យ ជួយខ្ញុំផង ខ្ញុំទើបវាយជាមួយយក្សមក!",
                NPCResponse(
                    reply="អូយ របួសធ្ងន់ណាស់! អង្គុយចុះ ខ្ញុំព្យាបាលឱ្យអ្នកភ្លាម។",
                    emotion="sad",
                    action="heal_player",
                    target="player",
                ),
            ),
            (
                "អរគុណគ្រូច្រើន! ខ្ញុំធូរស្រាលហើយ មានអីឱ្យខ្ញុំជួយវិញទេ?",
                NPCResponse(
                    reply="បើអ្នកមានកម្លាំងវិញហើយ ជួយបេះខ្ញីព្រៃនៅជើងភ្នំមកឱ្យខ្ញុំធ្វើថ្នាំបន្ថែមផង។",
                    emotion="happy",
                    action="offer_quest",
                    target="gather_ginger_07",
                ),
            ),
        ],
    },
    {
        "npc": "yeak",
        "overrides": {"player_hp": 90},
        "turns": [
            (
                "ឈប់សិនយក្ស! ខ្ញុំគ្រាន់តែចង់ដើរឆ្លងព្រៃទេ",
                NPCResponse(
                    reply="ហាហា ឆ្លងព្រៃរបស់យើងអ្ហេ៎? ទុកអាវុធឯងនៅទីនេះសិន បើមិនអ៊ីចឹងទេស្លាប់!",
                    emotion="angry",
                    action="attack",
                    target="player",
                ),
            ),
            (
                "មើលពន្លឺពិសិដ្ឋពីប្រាសាទបាយ័ននេះទៅ!",
                NPCResponse(
                    reply="អូយ! ពន្លឺនោះក្តៅណាស់! យើងរត់សិនហើយ កុំឱ្យជួបលើកក្រោយ!",
                    emotion="fearful",
                    action="flee",
                    target="deep_forest",
                ),
            ),
        ],
    },
    {
        "npc": "scout",
        "overrides": {"quest_status": "in_progress"},
        "turns": [
            (
                "ដារ៉ា ឯងឃើញទូកបាត់នៅម្តុំណា?",
                NPCResponse(
                    reply="ខ្ញុំឃើញស្នាមទូកនៅតាមផ្លូវទឹកសម្ងាត់ខាងលិចបង!",
                    emotion="curious",
                    action="give_clue",
                    target="secret_river_path",
                ),
            ),
            (
                "ល្អណាស់ តោះតាមខ្ញុំទៅរកវាឥឡូវ!",
                NPCResponse(
                    reply="បាទបង! ខ្ញុំដើរតាមពីក្រោយ តោះចេញដំណើរ!",
                    emotion="happy",
                    action="follow_player",
                    target="player",
                ),
            ),
        ],
    },
]

# Light ASR noise & spoken-Khmer variations to simulate Sota-ASR-Khmer-26M-ONNX output
ASR_PREFIXES = ["", "អេ ", "បាទ ", "សុំទោស ", "តើ ", "ហេ "]
ASR_SUFFIXES = ["", " ផង", " ណា", " បន្តិច", " ទៅ"]


def _apply_asr_variation(text: str, rng: random.Random) -> str:
    """Create mild spoken / ASR-like surface variation without corrupting meaning."""
    out = text
    # Occasionally drop punctuation (ASR transcripts often lack ? and !)
    if rng.random() < 0.45:
        out = out.replace("?", "").replace("!", "").replace("។", "").strip()
    # Occasionally remove spaces (common in Khmer ASR output)
    if rng.random() < 0.25:
        out = out.replace(" ", "")
    elif rng.random() < 0.25:
        prefix = rng.choice(ASR_PREFIXES)
        if prefix and not out.startswith(prefix.strip()):
            out = f"{prefix}{out}"
    return out.strip()


def _vary_context(base: NPCContext, overrides: dict, rng: random.Random) -> NPCContext:
    data = base.model_dump()
    data.update(overrides)
    if "player_hp" not in overrides:
        data["player_hp"] = rng.choice([45, 60, 75, 85, 95, 100])
    return NPCContext.model_validate(data)


def build_dataset(num_samples: int = 1200, seed: int = 42) -> list[dict]:
    """Build and validate MLX-format chat examples."""
    rng = random.Random(seed)
    examples: list[dict] = []

    # 1. Include all clean base single-turn pairs first
    for sc in SCENARIOS:
        base_ctx = ARCHETYPES[sc["npc"]]
        resp: NPCResponse = sc["response"]
        resp_json = resp.model_dump_json()
        for user_text in sc["inputs"]:
            ctx = _vary_context(base_ctx, sc["overrides"], rng)
            examples.append(
                {
                    "messages": [
                        {"role": "system", "content": build_system_prompt(ctx)},
                        {"role": "user", "content": user_text},
                        {"role": "assistant", "content": resp_json},
                    ]
                }
            )

    # 2. Include multi-turn conversations (and slight HP/ASR variations)
    for _ in range(18):
        for conv in MULTI_TURN_CONVERSATIONS:
            base_ctx = ARCHETYPES[conv["npc"]]
            ctx = _vary_context(base_ctx, conv["overrides"], rng)
            messages = [{"role": "system", "content": build_system_prompt(ctx)}]
            for user_text, resp in conv["turns"]:
                varied_user = _apply_asr_variation(user_text, rng) if rng.random() < 0.5 else user_text
                messages.append({"role": "user", "content": varied_user})
                messages.append({"role": "assistant", "content": resp.model_dump_json()})
            examples.append({"messages": messages})

    # 3. Sample ASR-augmented single-turn examples up to num_samples
    while len(examples) < num_samples:
        sc = rng.choice(SCENARIOS)
        base_ctx = ARCHETYPES[sc["npc"]]
        ctx = _vary_context(base_ctx, sc["overrides"], rng)
        user_text = _apply_asr_variation(rng.choice(sc["inputs"]), rng)
        resp: NPCResponse = sc["response"]
        examples.append(
            {
                "messages": [
                    {"role": "system", "content": build_system_prompt(ctx)},
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": resp.model_dump_json()},
                ]
            }
        )

    rng.shuffle(examples)
    return examples


def validate_examples(examples: list[dict]) -> dict[str, int]:
    """Validate every assistant message against NPCResponse schema and count actions."""
    action_counts: dict[str, int] = {}
    for idx, ex in enumerate(examples):
        for msg in ex["messages"]:
            if msg["role"] == "assistant":
                parsed = NPCResponse.model_validate_json(msg["content"])
                action_counts[parsed.action] = action_counts.get(parsed.action, 0) + 1
    if not examples:
        raise ValueError("Generated dataset is empty")
    return action_counts


@app.command()
def generate(
    out: Path = typer.Option(Path("data"), help="Output directory for train/valid/test JSONL"),
    num_samples: int = typer.Option(1200, help="Total conversation examples to generate"),
    seed: int = typer.Option(42, help="Random seed"),
) -> None:
    """Generate and validate train/valid/test JSONL splits for MLX LoRA fine-tuning."""
    out.mkdir(parents=True, exist_ok=True)
    examples = build_dataset(num_samples=num_samples, seed=seed)
    action_counts = validate_examples(examples)

    n_total = len(examples)
    n_test = max(60, int(n_total * 0.1))
    n_valid = max(60, int(n_total * 0.1))
    n_train = n_total - n_valid - n_test

    splits = {
        "train.jsonl": examples[:n_train],
        "valid.jsonl": examples[n_train : n_train + n_valid],
        "test.jsonl": examples[n_train + n_valid :],
    }

    for fname, rows in splits.items():
        path = out / fname
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    console.print(f"[bold green]Generated & validated {n_total} Khmer RPG examples -> {out}/[/bold green]")
    console.print(f"  train: {n_train} | valid: {n_valid} | test: {n_test}")

    table = Table(title="Action Distribution (Assistant Turns)")
    table.add_column("Action", style="cyan")
    table.add_column("Count", justify="right", style="green")
    for action, count in sorted(action_counts.items(), key=lambda x: -x[1]):
        table.add_row(action, str(count))
    console.print(table)


if __name__ == "__main__":
    app()

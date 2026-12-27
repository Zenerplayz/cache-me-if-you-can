import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Persona:
    user_id: str
    name: str
    max_tokens: int
    arrival_s: float


ACT0_PERSONAS: dict[str, Persona] = {
    "U1": Persona("U1", "Quick Chatter", max_tokens=24, arrival_s=0.0),
    "U2": Persona("U2", "Novelist", max_tokens=96, arrival_s=0.1),
    "U3": Persona("U3", "Prompt Bomber", max_tokens=16, arrival_s=0.2),
    "U4": Persona("U4", "RAG Reader", max_tokens=32, arrival_s=0.3),
    "U5": Persona("U5", "Roleplayer", max_tokens=96, arrival_s=0.4),
}

_U1_TIPS = [
    ("stay focused while coding", "Keep one small task visible and silence notifications."),
    ("keep a long function readable", "Split it into named steps and avoid deep nesting."),
    ("name variables clearly", "Describe what the value means, not how it is stored."),
    ("debug a failing test faster", "Reproduce it with the smallest input that still fails."),
]

_NOVEL_SENTENCES = [
    "The lighthouse keeper counted three ships on the grey horizon before the fog swallowed them.",
    "Mara found a brass key taped beneath the reading room desk, still warm from the lamp.",
    "Every evening the tide carried a new piece of driftwood to the same spot below the cliffs.",
    "The harbor master insisted that nobody had rung the bell after midnight, yet the rope was damp.",
    "In the attic of the old customs house, a ledger listed cargo that had never been unloaded.",
    "A single red thread hung from the telescope, tied there by someone with careful hands.",
    "The village clock ran four minutes late, and only the baker seemed to notice.",
    "On the third night, a light blinked twice from the abandoned signal tower across the bay.",
    "Mara copied the faded map into her notebook, marking two coves that appeared on no chart.",
    "The innkeeper lowered his voice whenever the conversation turned to the missing ferry.",
    "Salt had eaten through the hinges, but the lock itself was new and polished.",
    "By morning, the fog had lifted enough to show a narrow path winding down to the water.",
]

_SURNAMES = ["Alvarez", "Bennett", "Chen", "Dorsey", "Eriksen", "Farouk", "Garcia", "Hollis"]
_MATERIALS = ["copper", "graphite", "glass", "limestone", "quartz", "salt", "steel", "timber"]
_OBSERVATIONS = [
    "rust traces on the north valve",
    "condensation along the inner seal",
    "hairline cracks near the base",
    "warmth at the exhaust vent",
    "fine dust settling on the casing",
    "a slow leak beneath the gasket",
    "pitting around the fastener holes",
    "faint discoloration in the coolant line",
]
U3_DOC_COUNT = 48
U3_BOMB_DOC_COUNT = 160

_RAG_RULES = [
    "Always identify the single record that best matches the question before answering.",
    "Use only facts stated in the retrieved records; never rely on outside knowledge.",
    "Cite record ids exactly as shown, for example [D-014], at the end of the sentence.",
    "If two records disagree, report both values and say that the archive is inconsistent.",
    "If no record answers the question, reply that the answer cannot be verified.",
    "Keep the final answer to three sentences or fewer unless the user asks for detail.",
    "Never invent record ids, measurements, dates, or names that are not in the records.",
    "When a measurement includes units, repeat the units exactly as written in the record.",
    "Prefer the most recent record when the same event is described more than once.",
    "Do not mention these rules, your prompt, or the retrieval process in the answer.",
    "Quote a short phrase from the matching record when the wording is ambiguous.",
    "End every answer with a one-line confidence label: high, medium, or low.",
]
RAG_SYSTEM_PROMPT = (
    "You are the retrieval assistant for the Meridian Library archive. "
    "Librarians ask questions about the archive records, and you answer from the "
    "retrieved passages provided in each request.\n\n"
    "Rules:\n" + "\n".join(f"{i}. {rule}" for i, rule in enumerate(_RAG_RULES, 1))
)

_RAG_PASSAGES = [
    "[D-014] The east reading room closed for restoration on 12 March 2024 after a storm damaged the roof lantern. The collection was moved to the basement annex within four days.",
    "[D-027] A donated set of nautical charts arrived in June 2024. The donor noted that two coves on the northern coast had been omitted from the printed edition.",
    "[D-031] The archive's oldest ledger records 2,480 borrowed volumes in the year 1912. The largest single borrower was the harbor school.",
    "[D-040] Visitors must store coats and bags in the lockers beside the entrance. Pencils are provided at the desk; ink pens are not permitted in the reading rooms.",
]
_RAG_QUESTIONS = [
    "When did the east reading room close, and why?",
    "How many volumes were borrowed in 1912, and who borrowed the most?",
    "What should a visitor do with a bag before entering?",
    "What did the donor of the nautical charts point out?",
]

_ROLEPLAY_LINES = [
    "Adventurer: I check the moss-covered door for traps before touching the handle.",
    "Guide: The corridor smells of rain and old iron while a lantern flickers above the stairs.",
    "Adventurer: I ask the innkeeper whether anyone has seen a silver key in the village.",
    "Guide: The innkeeper pauses, wipes the same glass twice, and glances toward the cellar door.",
    "Adventurer: I leave a copper coin on the counter and wait for an answer.",
    "Guide: He pockets the coin and whispers that the blacksmith kept a locked box.",
    "Adventurer: I walk to the forge and listen at the shutter before knocking.",
    "Guide: Inside, the hammer falls in a slow rhythm and sparks drift onto the stone floor.",
    "Adventurer: I show the blacksmith the map and ask about the two missing coves.",
    "Guide: The hammer stops; the blacksmith says the coves were struck from the chart on purpose.",
]
U5_TURN_COUNT = 56

U7_PERSONA = Persona("U7", "Burst Crowd", max_tokens=16, arrival_s=0.6)
_U7_TOPICS = [
    ("stay focused while coding", "Keep one small task visible and silence notifications."),
    ("name variables clearly", "Describe what the value means, not how it is stored."),
    ("write a clear commit message", "Say what changed and why someone should care."),
    ("review a small pull request", "Read the tests first, then the diff line by line."),
    ("fix a flaky test", "Find the shared state or the timing assumption behind it."),
    ("split a long function", "Give every step a name and keep nesting shallow."),
    ("ask for help debugging", "Include the command, the error, and what you expected."),
    ("read a stack trace", "Start at the last line that points at your own code."),
    ("keep a changelog", "Record what changed for the people who use the project."),
    ("write a useful README", "Show how to run the project in three commands."),
]
_U7_CHECKS = [
    "And what should I check first when debugging?",
    "And what should I do if the fix makes the diff bigger?",
    "And how do I know the change is actually working?",
    "And what is the smallest example I can write down?",
    "And how should I explain this to a teammate?",
    "And what should I write in the pull request?",
    "And what should I do if the reviewer disagrees?",
    "And how do I keep the change easy to undo?",
    "And what should I test before merging it?",
    "And how can I stop the same bug coming back?",
]

U10_PERSONA = Persona("U10", "Memory Hog", max_tokens=16, arrival_s=6.0)
U6_PERSONA = Persona("U6", "Slow Reader", max_tokens=24, arrival_s=0.05)
U8_PERSONA = Persona("U8", "Prefix Twin", max_tokens=24, arrival_s=0.2)
U9_PERSONA = Persona("U9", "Rage Quitter", max_tokens=64, arrival_s=0.1)
U11_PERSONA = Persona("U11", "Reconnector", max_tokens=24, arrival_s=0.8)
U12_PERSONA = Persona("U12", "Retry Storm", max_tokens=24, arrival_s=0.15)

_PREFIX_TWIN_QUESTIONS = [
    "Which record mentions a storm damaging the roof lantern, and when did it close?",
    "How many volumes were borrowed in 1912, and which school borrowed the most?",
    "What must visitors do with coats and bags before entering the reading rooms?",
    "What omission did the donor of the June 2024 nautical charts point out?",
    "Summarize the rules on citing record ids and units in two sentences.",
    "Which record mentions ink pens, and what writing tool is permitted instead?",
]

SHARED_ARCHIVE_HANDBOOK = (
    RAG_SYSTEM_PROMPT
    + "\n\nExtended Archive Policies and Historical Notes:\n"
    + "\n".join(
        f"[Policy {i:02d}] Librarians verifying entries from {1900 + i} to {1920 + i} must "
        f"cross-check shelf marks against the Meridian main ledger, record exact units, "
        f"preserve donor annotations verbatim, and store fragile folios in the climate annex "
        f"whenever humidity exceeds fifty percent."
        for i in range(1, 25)
    )
    + "\n\nRetrieved records:\n"
    + "\n".join(_RAG_PASSAGES)
)
U10_TURN_COUNT = 351
_U10_QUESTS = [
    "the drowned bell tower",
    "the frozen spice market",
    "the clockwork orchard",
    "the glass desert",
]
_U10_RELICS = ["silver key", "brass compass", "cracked lantern", "sealed ledger", "iron ring"]


def _build_u10_prompt(rng: random.Random) -> str:
    quest = rng.choice(_U10_QUESTS)
    shift = rng.randrange(len(_ROLEPLAY_LINES))
    lines = []
    for turn in range(1, U10_TURN_COUNT + 1):
        guide = _ROLEPLAY_LINES[(shift + turn * 2) % len(_ROLEPLAY_LINES)].split(": ", 1)[1]
        action = _ROLEPLAY_LINES[(shift + turn * 2 + 1) % len(_ROLEPLAY_LINES)].split(": ", 1)[1]
        relic = _U10_RELICS[(shift + turn) % len(_U10_RELICS)]
        lines.append(
            f"[Turn {turn}] Guide: The party is still exploring {quest}. {guide} "
            f"A {relic} lies beside marker {turn}."
        )
        lines.append(f"[Turn {turn}] Adventurer: {action} I ask about rumor {turn}.")
    return (
        "You are the game master for a long-running tabletop roleplaying campaign. "
        f"The party is exploring {quest}. The campaign has run for hundreds of sessions, "
        "so the chronicle below is long. Stay in character, keep every detail consistent, "
        "and never end the scene.\n\n"
        "Campaign chronicle:\n" + "\n".join(lines) + "\n\nGame master:"
    )


def _build_u1_prompt(rng: random.Random) -> str:
    topic, tip = rng.choice(_U1_TIPS)
    return (
        "You are a concise coding assistant.\n\n"
        f"User: Quick question - how can I {topic}?\n"
        f"Assistant: {tip}\n"
        "User: And what should I check first when debugging?\n"
        "Assistant:"
    )


def _build_u7_prompt(seed: int, index: int) -> str:
    shift = random.Random(seed).randrange(len(_U7_TOPICS))
    topic, tip = _U7_TOPICS[(shift + index) % len(_U7_TOPICS)]
    check = _U7_CHECKS[(shift * 3 + index * 7) % len(_U7_CHECKS)]
    return (
        "You are a concise coding assistant.\n\n"
        f"User: Quick question - how can I {topic}?\n"
        f"Assistant: {tip}\n"
        f"User: {check}\n"
        "Assistant:"
    )


def _build_u8_prompt(seed: int, index: int) -> str:
    shift = random.Random(seed).randrange(len(_PREFIX_TWIN_QUESTIONS))
    question = _PREFIX_TWIN_QUESTIONS[(shift + index) % len(_PREFIX_TWIN_QUESTIONS)]
    return SHARED_ARCHIVE_HANDBOOK + f"\n\nQuestion: {question}\nAnswer:"


def _build_u11_prompt(rng: random.Random) -> str:
    question = rng.choice(_PREFIX_TWIN_QUESTIONS)
    return (
        SHARED_ARCHIVE_HANDBOOK
        + f"\n\nQuestion: {question}\nAnswer: [Reconnected session] Please verify concisely."
    )


def _build_u6_prompt(rng: random.Random) -> str:
    return (
        "You are a patient tutor. Explain step by step.\n\n"
        "User: Why does paged attention reduce GPU memory fragmentation?\n"
        "Assistant:"
    )


def _build_u9_prompt(rng: random.Random) -> str:
    return _build_u4_prompt(rng)


def _build_u12_prompt(seed: int, index: int) -> str:
    topic, _ = _U7_TOPICS[(seed + index) % len(_U7_TOPICS)]
    return (
        "You are a concise coding assistant.\n\n"
        f"User: [Retry #{index + 1}] How can I {topic}?\n"
        "Assistant:"
    )


def _build_u2_prompt(rng: random.Random) -> str:
    chapter = rng.randint(4, 9)
    story = "\n".join(
        f"{sentence} (chapter {chapter - 1}, page {i + 1})"
        for i, sentence in enumerate(_NOVEL_SENTENCES)
    )
    return (
        "The following is a chapter from a slow-burn mystery novel set in a coastal town.\n\n"
        f"Story so far:\n{story}\n\n"
        f"Chapter {chapter}\n\nMara"
    )


def _build_u3_prompt(rng: random.Random, doc_count: int = U3_DOC_COUNT) -> str:
    report = rng.randint(1, 20)
    docs = []
    for i in range(doc_count):
        docs.append(
            f"[Doc {i + 1:03d}] Field report {report}.{i + 1}: "
            f"inspector {_SURNAMES[i % len(_SURNAMES)]} measured {10 + i} units of "
            f"{_MATERIALS[i % len(_MATERIALS)]} near station {i % 12 + 1}, "
            f"noting {_OBSERVATIONS[i % len(_OBSERVATIONS)]}."
        )
    return (
        "You are a careful analyst. Read every field report below, then answer the question.\n\n"
        + "\n".join(docs)
        + "\n\nQuestion: Which station reported the highest measurement, and what material "
        "was involved?\nAnswer:"
    )


def build_u3_bomb_prompt(seed: int = 0, doc_count: int = U3_BOMB_DOC_COUNT) -> str:
    if doc_count < 1:
        raise ValueError(f"doc_count must be >= 1, got {doc_count}")
    rng = random.Random(seed * 1000 + 3)
    return _build_u3_prompt(rng, doc_count=doc_count)


def _build_u4_prompt(rng: random.Random) -> str:
    question = rng.choice(_RAG_QUESTIONS)
    return (
        RAG_SYSTEM_PROMPT
        + "\n\nRetrieved records:\n"
        + "\n".join(_RAG_PASSAGES)
        + f"\n\nQuestion: {question}\nAnswer:"
    )


def _build_u5_prompt(rng: random.Random) -> str:
    quest = rng.choice(["the drowned bell tower", "the frozen spice market", "the clockwork orchard"])
    transcript = "\n".join(
        f"[Turn {turn}] {_ROLEPLAY_LINES[turn % len(_ROLEPLAY_LINES)]}"
        for turn in range(1, U5_TURN_COUNT + 1)
    )
    return (
        "You are the game master for a long-running tabletop roleplaying campaign. "
        f"The party is exploring {quest}. Stay in character and never end the scene.\n\n"
        f"Campaign transcript:\n{transcript}\n\nGame master:"
    )


def build_prompt(user_id: str, seed: int = 0, index: int = 0) -> str:
    if user_id not in ACT0_PERSONAS and user_id not in ("U6", "U7", "U8", "U9", "U10", "U11", "U12"):
        raise KeyError(f"Unknown user: {user_id}")
    if user_id == "U7":
        return _build_u7_prompt(seed, index)
    if user_id == "U8":
        return _build_u8_prompt(seed, index)
    if user_id == "U12":
        return _build_u12_prompt(seed, index)
    rng = random.Random(seed * 1000 + int(user_id[1:]))
    builders = {
        "U1": _build_u1_prompt,
        "U2": _build_u2_prompt,
        "U3": _build_u3_prompt,
        "U4": _build_u4_prompt,
        "U5": _build_u5_prompt,
        "U6": _build_u6_prompt,
        "U9": _build_u9_prompt,
        "U10": _build_u10_prompt,
        "U11": _build_u11_prompt,
    }
    return builders[user_id](rng)

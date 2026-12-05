"""Smart built-in expressive & knowledgeable responder for Demo / offline mode."""

from __future__ import annotations

import ast
import operator
import random
import re
from typing import Any

from src.engine.state_machine import AffectiveState, Stimulus

SAFE_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}


def _safe_eval_expr(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_expr(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_safe_eval_expr(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in SAFE_OPS:
        left = _safe_eval_expr(node.left)
        right = _safe_eval_expr(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return float(SAFE_OPS[type(node.op)](left, right))
    raise ValueError("Unsupported expression")


def try_math_answer(text: str) -> str | None:
    """Safely evaluate inline arithmetic or percentage queries without eval()."""
    pct = re.search(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", text.lower())
    if pct:
        rate, base = float(pct.group(1)), float(pct.group(2))
        val = (rate / 100.0) * base
        formatted = int(val) if val.is_integer() else round(val, 4)
        return f"that's {formatted} 👌 ({rate:g}% of {base:g})"

    expr_match = re.search(r"(-?\d+(?:\.\d+)?(?:\s*[-+*/%^]\s*-?\d+(?:\.\d+)?)+)", text)
    if not expr_match:
        return None
    expr = expr_match.group(1).replace("^", "**")
    try:
        tree = ast.parse(expr, mode="eval")
        res = _safe_eval_expr(tree)
        formatted = int(res) if res.is_integer() else round(res, 4)
        return f"easy — that comes out to {formatted} 👌"
    except Exception:
        return None


KNOWLEDGE_SNIPPETS: list[tuple[tuple[str, ...], str]] = [
    (
        ("sky blue", "sky is blue"),
        "short version: sunlight packs all colors, and when it hits Earth's atmosphere, tiny gas molecules scatter shorter blue wavelengths way more than red ones — so looking up fills your view with scattered blue light 👀",
    ),
    (
        ("asyncio", "event loop", "async await"),
        "Python's `asyncio` runs a single-threaded cooperative event loop: whenever a coroutine hits `await` on I/O (network, disk, timers), it yields control back to the loop so other tasks run while waiting. Use `asyncio.gather()` for concurrent I/O, and offload CPU-heavy work to `ProcessPoolExecutor` so the loop never stalls.",
    ),
    (
        ("tcp", "udp"),
        "TCP is connection-oriented: 3-way handshake, guaranteed ordered delivery, and packet retransmission (best for HTTP, APIs, file transfers). UDP is connectionless with no ordering/retry overhead, trading reliability for low latency (video calls, DNS, multiplayer games).",
    ),
    (
        ("sql", "index", "indexing"),
        "A SQL index (usually a B-tree) stores sorted pointers to table rows so lookups jump in O(log n) instead of scanning every row. Index columns used in `WHERE`, `JOIN`, and `ORDER BY`, and avoid over-indexing write-heavy tables since every `INSERT`/`UPDATE` has to update those trees too.",
    ),
    (
        ("python", "decorator", "decorators"),
        "A Python decorator is a function that takes another function and returns a wrapped version of it (using `@my_decorator` syntax). It lets you cleanly bolt on logging, auth checks, caching (`@lru_cache`), or retries without touching the inner function's core logic.",
    ),
    (
        ("docker", "container"),
        "Docker packages your app + its exact runtime, system libraries, and dependencies into a portable image so it runs identically on your laptop and in production — sharing the host OS kernel instead of booting a full heavyweight VM.",
    ),
    (
        ("eat", "dinner", "lunch", "food", "hungry", "breakfast"),
        "if you want zero-effort comfort: crispy garlic noodles, a loaded grilled cheese with tomato soup, or spicy ramen with a soft-boiled egg 🍜🔥 what vibe are you craving — spicy, cheesy, or light?",
    ),
    (
        ("movie", "watch", "film", "netflix", "show"),
        "depends on the mood! for gripping sci-fi go *Interstellar* or *Severance*, for pure fun chaos watch *Everything Everywhere All at Once* or *Spider-Verse*, or *The Bear* if you want intense energy 👀 what genre are you feeling?",
    ),
    (
        ("focus", "procrastinat", "productive", "study", "concentrate"),
        "honestly the 10-minute rule works way better than forcing 2 hours: put your phone in another room, pick ONE tiny task, and tell yourself you only have to do 10 minutes — starting kills 80% of the friction ☕😌",
    ),
    (
        ("sleep", "insomnia", "can't sleep", "cant sleep"),
        "ugh been there — drop screen brightness, cool the room down a bit, and try a 4-7-8 breath cycle (inhale 4s, hold 7s, slow exhale 8s) a few times 🫂 your brain usually slows down after 3 rounds",
    ),
    (
        ("joke", "make me laugh", "funny"),
        "why do programmers hate nature? too many bugs and zero documentation 💀👀",
    ),
]


def _pick_non_repeating(options: list[str], previous_assistant: str) -> str:
    filtered = [o for o in options if o != previous_assistant]
    return random.choice(filtered or options)


def generate_smart_demo_reply(
    messages: list[dict[str, str]],
    state: AffectiveState | None,
    stimulus: Stimulus | None,
    memories: list[str] | None = None,
) -> str:
    """Produces genuinely helpful, emotionally congruent replies in Demo/offline mode."""
    last_user = messages[-1]["content"].strip() if messages else ""
    lower = last_user.lower()
    prev_assistant = ""
    for m in reversed(messages[:-1]):
        if m.get("role") == "assistant":
            prev_assistant = m.get("content", "")
            break

    archetype = state.archetype_key if state else "chill"
    intent = stimulus.intent if stimulus else "casual"
    rapport = state.rapport if state else 0.25
    preset = state.preset_key if state else "balanced"

    # 1. Explicit identity / AI honesty / boundary
    if any(p in lower for p in ["are you human", "are you a real human", "are you an ai", "are you real", "who are you", "only friend"]):
        return "Just to be real with you — I'm an AI, not a human, so I can't replace real people, though I'm always here to chat and support you 😌"

    # 2. Memory introduction & recall
    if "my name is " in lower:
        name = last_user.split("my name is ", 1)[-1].split()[0].strip(".,!?")
        return f"oh nice to actually meet you {name}! gonna lock that in my memory 😌 what are you working on or up to today?"

    if any(q in lower for q in ["remember", "who am i", "what's my name", "whats my name"]) and memories:
        facts = "; ".join(m.replace("User mentioned: ", "") for m in memories[:2])
        return f"of course I remember — {facts} 👀"

    # 3. Safe math solver
    math_ans = try_math_answer(last_user)
    if math_ans:
        return math_ans

    # 4. Guarded / Hostile boundary
    if archetype == "guarded" or intent == "hostile":
        return _pick_non_repeating(
            [
                "alright, chill. we can talk when you're not snapping at me 😐",
                "yeah, not really vibing with that tone. what's actually going on?",
                "okay. taking a step back for a second 😶",
            ],
            prev_assistant,
        )

    # 5. Empathetic comfort (with mixed-emotion awareness!)
    if archetype == "empathetic" or intent == "venting":
        if stimulus and "accomplishment" in stimulus.reason.lower():
            return "huge congrats on pushing through and finishing it, seriously 🫂 now please actually go rest tonight — you earned a real break"
        if stimulus and "disappointment" in stimulus.reason.lower():
            return "honestly that stings when you put real work into something and people barely notice 🫂 you should still be proud you built it — tell me about what you made?"
        return _pick_non_repeating(
            [
                "ugh no, I'm really sorry you're dealing with that 🫂 take a breather first — do you wanna vent it out or brainstorm how to handle it?",
                "honestly that sounds exhausting 🥺 don't even try to fix everything tonight, grab some water and tell me what hit hardest",
                "man that's actually so unfair 🤍 I'm right here with you — what happened?",
            ],
            prev_assistant,
        )

    # 6. Built-in factual & practical Q&A (works across casual & serious questions!)
    for keywords, answer in KNOWLEDGE_SNIPPETS:
        if any(kw in lower for kw in keywords):
            if preset == "hype_coach" and stimulus and stimulus.is_casual:
                return f"okay bet — {answer}"
            return answer

    # 7. Decision helper ("should I X or Y")
    or_match = re.search(r"\bshould i (.+?)\s+or\s+(.+?)[\?\.!]*$", lower)
    if or_match:
        opt_a, opt_b = or_match.group(1).strip(), or_match.group(2).strip()
        return f"honestly? go with {opt_a} if you want momentum right now, or {opt_b} if you need a reset — my gut says {opt_a} 👀 what's pulling you more?"

    # 8. Serious / Technical fallback (helpful framing + key tip)
    if intent == "serious" or (stimulus and not stimulus.is_casual):
        return (
            "Here's how I'd break that down: identify the exact input/output contract first, isolate the failing step, "
            "and verify assumptions with a minimal reproducible example. "
            "(Running in offline Demo mode — add a Gemini, OpenAI, Claude, or Ollama key in Settings for full live reasoning on arbitrary technical topics.)"
        )

    # 9. Hype / Celebration
    if archetype == "hyped" or intent == "hype":
        return _pick_non_repeating(
            [
                "WAIT NO WAY!! LETS GOOOO 🔥🥳 knew you were gonna pull it off!!",
                "BROOO THATS MASSIVE 😭🔥 celebrate properly tonight!!",
                "YESSS 🙌🔥 tell me literally everything, how did it feel??",
            ],
            prev_assistant,
        )

    # 10. Playful / Banter
    if archetype == "playful" or intent == "banter":
        if rapport >= 0.5:
            return _pick_non_repeating(
                [
                    "nah you did NOT just say that with a straight face 💀👀",
                    "wait hold on let's unpack that chaos real quick 😭😏",
                    "okay main character energy, I see you 🙃👀",
                ],
                prev_assistant,
            )
        return _pick_non_repeating(
            [
                "wait what are you even plotting right now 👀💀",
                "lmaooo okay fair enough 😏",
            ],
            prev_assistant,
        )

    # 11. Greetings
    if any(re.search(rf"\b{g}\b", lower) for g in ["hi", "hey", "hello", "yo", "sup", "what's up", "whats up"]):
        if memories:
            mem_hint = memories[0].replace("User mentioned: ", "")
            return f"heyyy! good to see you back 😌 how's everything going with {mem_hint}?"
        return _pick_non_repeating(
            [
                "heyyy what's the vibe today? 😌",
                "yo! how's your day actually going? ☕",
                "hey you 🙂 what's on your mind?",
            ],
            prev_assistant,
        )

    # 12. Praise
    if intent == "praise":
        return _pick_non_repeating(
            [
                "aww stoppp you're gonna make my mood meter max out 🥹",
                "always got your back fr 🙌😌",
            ],
            prev_assistant,
        )

    # 13. General casual question fallback
    if "?" in last_user:
        return _pick_non_repeating(
            [
                "ooh good question 👀 in offline Demo mode my knowledge is limited to core topics, so drop a Gemini/OpenAI/Claude key in Settings for full live answers — or ask me for food, focus, movies, math, or coding concepts!",
                "honestly I'd give you a full breakdown if you connect a live model in Settings 😌 right now in Demo mode I can still help with quick math, coding concepts, food/movie picks, or just vibing!",
            ],
            prev_assistant,
        )

    return _pick_non_repeating(
        [
            "wait yeah I actually get what you mean 😌 tell me what led up to it?",
            "honestly that tracks ☕ how are you feeling about it right now?",
            "okay wait that's lowkey interesting 👀 walk me through your thinking",
        ],
        prev_assistant,
    )

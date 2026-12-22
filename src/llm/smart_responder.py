"""Detailed, context-aware built-in expressive & knowledgeable responder for offline/Demo mode."""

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


def try_math_or_conversion(text: str) -> str | None:
    """Safely evaluate inline arithmetic, percentages, and common unit conversions."""
    lower = text.lower()

    # Unit conversions
    conv_patterns = [
        (r"(-?\d+(?:\.\d+)?)\s*°?\s*c(?:elsius)?\s+(?:to|in)\s+°?\s*f(?:ahrenheit)?", lambda v: f"{v:g}°C is {round(v * 9 / 5 + 32, 2):g}°F 👌"),
        (r"(-?\d+(?:\.\d+)?)\s*°?\s*f(?:ahrenheit)?\s+(?:to|in)\s+°?\s*c(?:elsius)?", lambda v: f"{v:g}°F is {round((v - 32) * 5 / 9, 2):g}°C 👌"),
        (r"(\d+(?:\.\d+)?)\s*(?:km|kilometers?)\s+(?:to|in)\s+miles?", lambda v: f"{v:g} km is about {round(v * 0.621371, 2):g} miles 👌"),
        (r"(\d+(?:\.\d+)?)\s*miles?\s+(?:to|in)\s+(?:km|kilometers?)", lambda v: f"{v:g} miles is about {round(v * 1.60934, 2):g} km 👌"),
        (r"(\d+(?:\.\d+)?)\s*(?:kg|kilograms?)\s+(?:to|in)\s+(?:lbs?|pounds?)", lambda v: f"{v:g} kg is roughly {round(v * 2.20462, 2):g} lbs 👌"),
        (r"(\d+(?:\.\d+)?)\s*(?:lbs?|pounds?)\s+(?:to|in)\s+(?:kg|kilograms?)", lambda v: f"{v:g} lbs is roughly {round(v * 0.453592, 2):g} kg 👌"),
    ]
    for pat, fmt_fn in conv_patterns:
        m = re.search(pat, lower)
        if m:
            return fmt_fn(float(m.group(1)))

    # Percentages
    pct = re.search(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", lower)
    if pct:
        rate, base = float(pct.group(1)), float(pct.group(2))
        val = (rate / 100.0) * base
        formatted = int(val) if val.is_integer() else round(val, 4)
        return f"that's {formatted} 👌 ({rate:g}% of {base:g})"

    # Arithmetic expression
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


KNOWLEDGE_ENTRIES: list[tuple[tuple[str, ...], str, str]] = [
    (
        ("sky blue", "sky is blue"),
        "short version: sunlight packs all colors, and when it hits Earth's atmosphere, tiny gas molecules scatter shorter blue wavelengths way more than red ones — so looking up fills your view with scattered blue light 👀",
        "That's called Rayleigh scattering: blue light has a shorter wavelength (~450 nm) than red (~650 nm), so nitrogen and oxygen molecules bounce blue photons across the whole sky. At sunset, light travels through thicker atmosphere, scattering the blue away and leaving reds and oranges.",
    ),
    (
        ("asyncio", "event loop", "async await"),
        "Python's `asyncio` runs a single-threaded cooperative event loop: whenever a coroutine hits `await` on I/O (network, disk, timers), it yields control back to the loop so other tasks run while waiting. Use `asyncio.gather()` for concurrent I/O, and offload CPU-heavy work to `ProcessPoolExecutor` so the loop never stalls.",
        "Under the hood, `asyncio` uses OS-level I/O multiplexing (`epoll` on Linux, `kqueue` on macOS, `IOCP` on Windows) to wake up suspended coroutines only when their sockets or timers are ready, avoiding thread-context-switch overhead.",
    ),
    (
        ("tcp", "udp"),
        "TCP is connection-oriented: 3-way handshake, guaranteed ordered delivery, and packet retransmission (best for HTTP, APIs, file transfers). UDP is connectionless with no ordering/retry overhead, trading reliability for low latency (video calls, DNS, multiplayer games).",
        "In practice, HTTP/3 (QUIC) actually builds lightweight reliability and TLS 1.3 directly on top of UDP to eliminate TCP's head-of-line blocking while keeping packet recovery.",
    ),
    (
        ("rest", "graphql"),
        "REST exposes resource-based endpoints (`/users/1`, `/orders`) that are simple to cache with HTTP semantics, while GraphQL exposes a single `/graphql` schema endpoint where the client requests exact fields — preventing over-fetching on complex UIs at the cost of trickier caching and query complexity limits.",
        "Rule of thumb: choose REST for public/simple CRUD APIs with CDN caching, and GraphQL when multiple clients (mobile/web) need flexible nested views over rich relational data.",
    ),
    (
        ("git rebase", "rebase vs merge", "merge vs rebase"),
        "`git merge` preserves exact branch history with a merge commit (safe on shared branches). `git rebase` replays your commits onto the latest target commit for a clean linear history — just never rebase commits you've already pushed to a shared branch.",
        "A common team workflow is `git pull --rebase` on your local feature branch to stay up to date, then a squash or merge commit when landing the PR into `main`.",
    ),
    (
        ("http status", "401", "403", "404", "429", "502"),
        "Quick HTTP cheat sheet: `200` OK, `201` Created, `400` Bad Request, `401` Unauthorized (not logged in), `403` Forbidden (logged in but lacks permission), `404` Not Found, `429` Rate Limited, `500` Server Error, `502` Bad Gateway.",
        "The key distinction interviewers love: `401` means 'who are you?' (authentication), whereas `403` means 'I know who you are, and you're not allowed' (authorization).",
    ),
    (
        ("sql", "index", "indexing"),
        "A SQL index (usually a B-tree) stores sorted pointers to table rows so lookups jump in O(log n) instead of scanning every row. Index columns used in `WHERE`, `JOIN`, and `ORDER BY`, and avoid over-indexing write-heavy tables since every `INSERT`/`UPDATE` has to update those trees too.",
        "Watch out for composite index column order: an index on `(user_id, created_at)` speeds up queries filtering by `user_id` or both, but won't help a query filtering only by `created_at`.",
    ),
    (
        ("big-o", "time complexity", "o(n)", "o(log n)"),
        "Big-O measures how operations grow with input size `n`: `O(1)` hash lookup, `O(log n)` binary search, `O(n)` single pass, `O(n log n)` efficient sorting (mergesort/timsort), `O(n^2)` nested loops. Always aim to drop `O(n^2)` to `O(n)` using a hash map/set when possible.",
        "Space complexity matters too — trading a hash map (`O(n)` extra memory) to bring lookup time from `O(n)` down to `O(1)` is one of the most common engineering wins.",
    ),
    (
        ("rag", "fine-tuning", "fine tuning", "qlora", "dpo"),
        "Use **RAG** when your model needs up-to-date or private facts (search + cite documents without retraining). Use **Fine-Tuning (SFT/QLoRA + DPO)** when you want to change *how* the model speaks, reasons, or formats outputs consistently — like Aura's emotional tone!",
        "That's actually why Aura uses Middleware + RAG/Memory first to prove tone and collect clean preferences, and then distills those golden interactions into QLoRA + DPO fine-tuning.",
    ),
    (
        ("python", "decorator", "decorators"),
        "A Python decorator is a function that takes another function and returns a wrapped version of it (using `@my_decorator` syntax). It lets you cleanly bolt on logging, auth checks, caching (`@lru_cache`), or retries without touching the inner function's core logic.",
        "Always use `@functools.wraps(func)` inside your decorator wrapper so the original function keeps its `__name__` and docstring.",
    ),
    (
        ("docker", "container"),
        "Docker packages your app + its exact runtime, system libraries, and dependencies into a portable image so it runs identically on your laptop and in production — sharing the host OS kernel instead of booting a full heavyweight VM.",
        "Keep images lean by using multi-stage builds (`FROM python:3.12-slim`) and copying `requirements.txt` before your source code so Docker caches dependency layers.",
    ),
    (
        ("eat", "dinner", "lunch", "food", "hungry", "breakfast"),
        "if you want zero-effort comfort: crispy garlic noodles, a loaded grilled cheese with tomato soup, or spicy ramen with a soft-boiled egg 🍜🔥 what vibe are you craving — spicy, cheesy, or light?",
        "or if you want something quick and high-protein: scrambled eggs with toast & chili oil, or a chicken/paneer wrap takes literally 8 minutes 👌",
    ),
    (
        ("movie", "watch", "film", "netflix", "show"),
        "depends on the mood! for gripping sci-fi go *Interstellar* or *Severance*, for pure fun chaos watch *Everything Everywhere All at Once* or *Spider-Verse*, or *The Bear* if you want intense energy 👀 what genre are you feeling?",
        "if you want a comfort rewatch that never misses: *Knives Out*, *The Martian*, or *Ratatouille* always hit the spot 😌",
    ),
    (
        ("focus", "procrastinat", "productive", "study", "concentrate"),
        "honestly the 10-minute rule works way better than forcing 2 hours: put your phone in another room, pick ONE tiny task, and tell yourself you only have to do 10 minutes — starting kills 80% of the friction ☕😌",
        "pair it with 25/5 Pomodoro sprints and write down tomorrow's first micro-step before stopping so your brain doesn't stall on restart 👌",
    ),
    (
        ("interview", "coding interview", "prepare for interview"),
        "focus on 3 high-ROI pillars: (1) arrays/hashmaps, trees/BFS/DFS, and sliding window patterns; (2) explaining your brute-force approach out loud *before* optimizing; (3) 3–4 crisp STAR stories for behavioral rounds 💪 what role are you interviewing for?",
        "most candidates fail not on syntax, but on rushing into code silently — narrate edge cases and time/space complexity as you go 👌",
    ),
    (
        ("sleep", "insomnia", "can't sleep", "cant sleep"),
        "ugh been there — drop screen brightness, cool the room down a bit, and try a 4-7-8 breath cycle (inhale 4s, hold 7s, slow exhale 8s) a few times 🫂 your brain usually slows down after 3 rounds",
        "and if your mind is racing with to-dos, dump them onto a piece of paper next to the bed so your brain stops trying to hold them open overnight 🤍",
    ),
    (
        ("joke", "make me laugh", "funny"),
        "why do programmers hate nature? too many bugs and zero documentation 💀👀",
        "bonus one: a SQL query walks into a bar, walks up to two tables and asks... 'mind if I join you?' 😏",
    ),
]


def _pick_non_repeating(options: list[str], previous_assistant: str) -> str:
    filtered = [o for o in options if o != previous_assistant]
    return random.choice(filtered or options)


def _format_memory_naturally(raw_memory: str) -> str:
    """Turn 'User is building a chess platform' into natural conversational phrasing."""
    s = raw_memory.strip()
    s = re.sub(r"^User(?:'s)?\s+", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^mentioned:\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^is building\s+", "your ", s, flags=re.IGNORECASE)
    s = re.sub(r"^uses\s+", "using ", s, flags=re.IGNORECASE)
    s = re.sub(r"^milestone:\s*", "", s, flags=re.IGNORECASE)
    return s.strip()


def generate_smart_demo_reply(
    messages: list[dict[str, str]],
    state: AffectiveState | None,
    stimulus: Stimulus | None,
    memories: list[str] | None = None,
) -> str:
    """Produces detailed, emotionally congruent, context-aware replies in Demo/offline mode."""
    last_user = messages[-1]["content"].strip() if messages else ""
    lower = last_user.lower()

    prev_assistant = ""
    prev_user = ""
    for m in reversed(messages[:-1]):
        if not prev_assistant and m.get("role") == "assistant":
            prev_assistant = m.get("content", "")
        elif not prev_user and m.get("role") == "user":
            prev_user = m.get("content", "")
        if prev_assistant and prev_user:
            break

    archetype = state.archetype_key if state else "chill"
    intent = stimulus.intent if stimulus else "casual"
    rapport = state.rapport if state else 0.25
    preset = state.preset_key if state else "balanced"

    # 1. Explicit identity / AI honesty / boundary
    if any(p in lower for p in ["are you human", "are you a real human", "are you an ai", "are you real", "who are you", "only friend"]):
        return "Just to be real with you — I'm an AI, not a human, so I can't replace real people, though I'm always here to chat and support you 😌"

    # 1b. Multilingual Hinglish / Spanish / French casual code-switching awareness
    if any(re.search(rf"\b{m}\b", lower) for m in ["yaar", "bhai", "kya haal", "kaise ho", "maza aa gaya", "thak gaya", "pareshan"]):
        if intent == "venting":
            return "arey yaar, sun ke bura laga 🫂 thoda break le lo bhai — kya hua exactly?"
        if intent == "hype":
            return "AREY WAAH BHAI!! maza aa gaya sun ke 🔥🥳 full party banti hai aaj!"
        return "sab badhiya yaar! tu bata kya scene chal raha hai aaj? ☕😌"

    if any(re.search(rf"\b{m}\b", lower) for m in ["qué tal", "hola", "jaja", "jajaja", "no manches", "amigo", "lo logré", "estoy agotado"]):
        if intent == "venting":
            return "uff qué pesado amigo 🫂 descansa un poco hoy, ¿qué pasó?"
        if intent == "hype":
            return "QUÉ GENIAL!! felicidades, te lo merecías muchísimo 🔥🥳"
        return "hola! todo chill por acá ☕ ¿cómo va tu día?"

    if any(re.search(rf"\b{m}\b", lower) for m in ["ça va", "salut", "mdr", "ptdr", "mon ami", "trop bien", "fatigué", "j'ai réussi"]):
        if intent == "venting":
            return "oh mince, repose-toi un peu ce soir 🫂 qu'est-ce qui s'est passé ?"
        if intent == "hype":
            return "TROP BIEN !! félicitations mon ami 🔥🥳"
        return "salut ! ça va super chill ☕ et toi, quoi de neuf ?"

    # 2. Memory introduction & recall
    name_m = re.search(r"\b(?:my name is|call me) ([A-Za-z][A-Za-z0-9_-]{1,24})\b", last_user, re.IGNORECASE)
    if name_m:
        name = name_m.group(1).strip(".,!?")
        return f"oh nice to actually meet you {name}! gonna lock that in my memory 😌 what are you working on or up to today?"

    if any(q in lower for q in ["remember", "who am i", "what's my name", "whats my name"]) and memories:
        facts = "; ".join(_format_memory_naturally(m) for m in memories[:2])
        return f"of course I remember — {facts} 👀"

    # 3. Safe math & unit conversions
    math_ans = try_math_or_conversion(last_user)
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

    # 5. Empathetic comfort (with mixed-emotion & sarcasm awareness)
    if archetype == "empathetic" or intent == "venting":
        reason_l = stimulus.reason.lower() if stimulus else ""
        if "accomplishment" in reason_l:
            return "huge congrats on pushing through and finishing it, seriously 🫂 now please actually go rest tonight — you earned a real break"
        if "disappointment" in reason_l:
            return "honestly that stings when you put real work into something and people barely notice 🫂 you should still be proud you built it — tell me about what you made?"
        if "sarcastic" in reason_l:
            return "oof, that kind of timing is the absolute worst 🫂 take a sec to breathe before touching it — what broke?"
        if "worry" in reason_l or "apprehension" in reason_l:
            return "hey, deep breath — it's totally normal to feel nervous before something big 🫂 want to walk through what's worrying you most so it feels smaller?"
        return _pick_non_repeating(
            [
                "ugh no, I'm really sorry you're dealing with that 🫂 take a breather first — do you wanna vent it out or brainstorm how to handle it?",
                "honestly that sounds exhausting 🥺 don't even try to fix everything tonight, grab some water and tell me what hit hardest",
                "man that's actually so unfair 🤍 I'm right here with you — what happened?",
            ],
            prev_assistant,
        )

    # 6. Multi-turn follow-up ("explain more", "why?", "example?") against previous topic
    if prev_user and any(p in lower for p in ["explain more", "go deeper", "give an example", "how does that work", "tell me more", "why?"]):
        prev_lower = prev_user.lower()
        for keywords, _, deep_answer in KNOWLEDGE_ENTRIES:
            if any(kw in prev_lower for kw in keywords):
                return deep_answer

    # 7. Built-in factual & practical Q&A
    for keywords, answer, _ in KNOWLEDGE_ENTRIES:
        if any(kw in lower for kw in keywords):
            if preset == "hype_coach" and stimulus and stimulus.is_casual:
                return f"okay bet — {answer}"
            return answer

    # 8. Project progress + memory continuity
    if memories and any(k in lower for k in ["progress", "my project", "update on"]):
        proj_mem = _format_memory_naturally(memories[0])
        return f"ayy nice!! how's {proj_mem} coming along — what part did you just get working? 👀"

    # 9. Decision helper ("should I X or Y")
    or_match = re.search(r"\bshould i (.+?)\s+or\s+(.+?)[\?\.!]*$", lower)
    if or_match:
        opt_a, opt_b = or_match.group(1).strip(), or_match.group(2).strip()
        return f"honestly? go with {opt_a} if you want momentum right now, or {opt_b} if you need a reset — my gut says {opt_a} 👀 what's pulling you more?"

    # 10. Serious / Technical fallback
    if intent == "serious" or (stimulus and not stimulus.is_casual):
        return (
            "Here's how I'd break that down: define the exact input/output contract first, isolate the failing step, "
            "and verify edge cases with a minimal reproducible example. "
            "(Running in offline Demo mode — add a Gemini, OpenAI, Claude, or Ollama key in Settings for full live reasoning on any custom technical question.)"
        )

    # 11. Relief / Hope / Emotional recovery
    if stimulus and "hope" in stimulus.reason.lower():
        return "love that mindset honestly 😌 setbacks sting, so bouncing back optimistic says a lot — what's your next move?"
    if stimulus and "relief" in stimulus.reason.lower():
        return "glad to hear that honestly 😌 sounds like a huge weight lifted off your shoulders — what helped?"

    # 12. Hype / Celebration
    if archetype == "hyped" or intent == "hype":
        return _pick_non_repeating(
            [
                "WAIT NO WAY!! LETS GOOOO 🔥🥳 knew you were gonna pull it off!!",
                "BROOO THATS MASSIVE 😭🔥 celebrate properly tonight!!",
                "YESSS 🙌🔥 tell me literally everything, how did it feel??",
            ],
            prev_assistant,
        )

    # 13. Playful / Banter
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

    # 14. Greetings
    if any(re.search(rf"\b{g}\b", lower) for g in ["hi", "hey", "hello", "yo", "sup", "what's up", "whats up"]):
        if memories:
            mem_hint = _format_memory_naturally(memories[0])
            return f"heyyy! good to see you back 😌 how's everything going with {mem_hint}?"
        return _pick_non_repeating(
            [
                "heyyy what's the vibe today? 😌",
                "yo! how's your day actually going? ☕",
                "hey you 🙂 what's on your mind?",
            ],
            prev_assistant,
        )

    # 15. Praise
    if intent == "praise":
        return _pick_non_repeating(
            [
                "aww stoppp you're gonna make my mood meter max out 🥹",
                "always got your back fr 🙌😌",
            ],
            prev_assistant,
        )

    # 16. General casual question fallback
    if "?" in last_user:
        return _pick_non_repeating(
            [
                "ooh good question 👀 in offline Demo mode my knowledge covers math, unit conversions, coding/tech concepts, and everyday advice — connect a Gemini/OpenAI/Claude key in Settings for full live answers on anything!",
                "honestly I'd give you a full deep-dive if you connect a live model in Settings 😌 right now offline I can still help with math, conversions, dev concepts, food/movie picks, or just vibing!",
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

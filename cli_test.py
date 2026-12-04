"""Interactive Terminal CLI for testing PAD emotional drift and emoji dynamics."""

from __future__ import annotations

import argparse
import asyncio

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.engine.pipeline import AffectivePipeline
from src.memory.session_store import SessionStore


def render_state_table(state: dict, stimulus: dict, occ: dict | None = None) -> Table:
    table = Table(show_header=False, box=None, padding=(0, 2))
    pad = state["pad"]
    table.add_row(
        "[bold cyan]Mood Archetype[/]",
        f"{state['archetype_label']} ({state['archetype']})",
        "[bold cyan]OCC Appraisal[/]",
        f"{(occ or {}).get('emotion', state.get('occ_emotion', '—'))}",
    )
    table.add_row(
        "[bold cyan]PAD Vector[/]",
        f"P={pad['pleasure']:+.2f}  A={pad['arousal']:+.2f}  D={pad['dominance']:+.2f}",
        "[bold cyan]Rapport / Intent[/]",
        f"{state['rapport']:.2f} ({state['rapport_label']}) • {stimulus['intent']}",
    )
    return table


async def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive AffectiveAI CLI")
    parser.add_argument("--provider", default=None, help="demo | gemini | openai | anthropic | ollama")
    parser.add_argument("--model", default=None, help="Optional model override")
    parser.add_argument("--preset", default="balanced", help="balanced | hype_coach | night_listener | witty_techie")
    args = parser.parse_args()

    console = Console()
    store = SessionStore()
    pipeline = AffectivePipeline(store=store)
    session = store.create_session(title="CLI Test Session")
    sid = session["session_id"]

    console.print(
        Panel.fit(
            "[bold green]Aura — AffectiveAI CLI v0.2[/]\n"
            f"Session: [dim]{sid}[/] | Preset: [cyan]{args.preset}[/]\n"
            "Commands: [bold]/quit[/] exit | [bold]/export[/] SFT JSONL | [bold]/dpo[/] DPO JSONL",
            border_style="green",
        )
    )

    while True:
        try:
            user_msg = console.input("\n[bold blue]You[/]: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not user_msg:
            continue
        if user_msg.lower() in {"/quit", "/exit", "exit"}:
            break
        if user_msg.lower() == "/export":
            console.print(Panel(store.export_training_jsonl(sid) or "(empty)", title="SFT JSONL"))
            continue
        if user_msg.lower() == "/dpo":
            console.print(Panel(store.export_dpo_jsonl(sid) or "(empty)", title="DPO JSONL"))
            continue

        result = await pipeline.process_turn(
            user_message=user_msg,
            session_id=sid,
            provider=args.provider,
            model=args.model,
            preset=args.preset,
        )
        console.print(f"\n[bold magenta]Aura[/]: {result.reply}")
        console.print(
            Panel(
                render_state_table(result.state, result.stimulus, result.occ),
                title="Affective Telemetry",
                border_style="dim",
            )
        )


if __name__ == "__main__":
    asyncio.run(main())

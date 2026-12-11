"""Interactive CLI chat to test Citta-NPC-Khmer with any RPG NPC archetype."""

from __future__ import annotations

import time
from pathlib import Path

import typer
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler
from rich.console import Console
from rich.panel import Panel

from citta_npc.dataset import ARCHETYPES
from citta_npc.schema import build_system_prompt, parse_npc_json

app = typer.Typer(help="Interactive terminal chat with Citta-NPC-Khmer.")
console = Console()


@app.command()
def main(
    npc: str = typer.Option("elder", help=f"NPC archetype: {', '.join(ARCHETYPES.keys())}"),
    model: str = typer.Option("dist/Citta-NPC-Khmer-4bit", help="Model path or HF ID"),
    adapter: Path | None = typer.Option(None, help="Optional LoRA adapter path"),
) -> None:
    """Chat live with a Khmer RPG NPC and inspect structured JSON actions."""
    if npc not in ARCHETYPES:
        raise typer.BadParameter(f"Unknown NPC '{npc}'. Choose from: {', '.join(ARCHETYPES)}")

    ctx = ARCHETYPES[npc]
    adapter_str = str(adapter) if adapter and adapter.exists() else None
    llm, tokenizer = load(model, adapter_path=adapter_str)

    history = [{"role": "system", "content": build_system_prompt(ctx)}]
    console.print(
        Panel(
            f"[bold yellow]{ctx.name}[/bold yellow] ({ctx.role}) — {ctx.location}\n"
            f"Type in Khmer (or 'quit' to exit).",
            title="Citta-NPC-Khmer Live Demo",
        )
    )

    while True:
        user_text = console.input("[bold cyan]Player > [/bold cyan]").strip()
        if not user_text or user_text.lower() in {"quit", "exit", "q"}:
            break
        history.append({"role": "user", "content": user_text})
        prompt = tokenizer.apply_chat_template(
            history, tokenize=False, add_generation_prompt=True
        )
        t0 = time.perf_counter()
        raw = generate(
            llm,
            tokenizer,
            prompt=prompt,
            max_tokens=180,
            sampler=make_sampler(temp=0.0),
            verbose=False,
        )
        ms = (time.perf_counter() - t0) * 1000
        history.append({"role": "assistant", "content": raw})

        parsed, err = parse_npc_json(raw)
        if parsed:
            console.print(
                f"[bold green]{ctx.name}[/bold green] [{parsed.emotion}] "
                f"([magenta]action={parsed.action}[/magenta], target={parsed.target}) "
                f"[dim]({ms:.0f}ms)[/dim]\n  {parsed.reply}"
            )
        else:
            console.print(f"[red]Raw ({err}):[/red] {raw}")


if __name__ == "__main__":
    app()

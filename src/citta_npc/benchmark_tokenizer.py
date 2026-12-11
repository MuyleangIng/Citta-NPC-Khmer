"""Benchmark Khmer tokenizer efficiency across candidate mobile base models."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table
from transformers import AutoTokenizer

app = typer.Typer(help="Benchmark Khmer tokenization fertility for mobile LLMs.")
console = Console()

DEFAULT_MODELS = [
    "google/gemma-3-1b-it",
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
]


@app.command()
def main(
    data_file: Path = typer.Option(Path("data/valid.jsonl"), help="Validation JSONL sample"),
    models: list[str] = typer.Option(DEFAULT_MODELS, help="Candidate Hugging Face model IDs"),
) -> None:
    """Measure average Khmer reply tokens & full-turn tokens for each candidate model."""
    rows = [json.loads(line) for line in data_file.read_text(encoding="utf-8").splitlines()[:50]]
    replies = []
    full_turns = []
    for row in rows:
        msgs = row["messages"]
        for m in msgs:
            if m["role"] == "assistant":
                replies.append(json.loads(m["content"])["reply"])
        full_turns.append("\n".join(m["content"] for m in msgs))

    table = Table(title="Khmer RPG Tokenizer Efficiency (Lower Tokens = Faster on Mobile)")
    table.add_column("Model", style="cyan")
    table.add_column("Vocab", justify="right")
    table.add_column("Avg Reply Tokens", justify="right", style="green")
    table.add_column("Chars / Token", justify="right", style="yellow")
    table.add_column("Avg Full-Turn Tokens", justify="right")
    table.add_column("Status")

    for model_id in models:
        try:
            tok = AutoTokenizer.from_pretrained(model_id)
            reply_lens = [len(tok.encode(r, add_special_tokens=False)) for r in replies]
            turn_lens = [len(tok.encode(t, add_special_tokens=False)) for t in full_turns]
            total_chars = sum(len(r) for r in replies)
            total_toks = sum(reply_lens)
            table.add_row(
                model_id,
                f"{tok.vocab_size:,}",
                f"{total_toks / len(reply_lens):.1f}",
                f"{total_chars / total_toks:.2f}",
                f"{sum(turn_lens) / len(turn_lens):.1f}",
                "[green]OK[/green]",
            )
        except Exception as exc:
            short_err = str(exc).splitlines()[0][:55]
            table.add_row(model_id, "-", "-", "-", "-", f"[red]{short_err}[/red]")

    console.print(table)


if __name__ == "__main__":
    app()

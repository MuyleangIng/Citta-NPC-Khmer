"""Evaluate Citta-NPC-Khmer on JSON validity, action/emotion accuracy, and latency."""

from __future__ import annotations

import json
import time
from pathlib import Path

import typer
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler
from rich.console import Console
from rich.table import Table

from citta_npc.schema import parse_npc_json

app = typer.Typer(help="Evaluate Citta-NPC-Khmer on held-out Khmer RPG test set.")
console = Console()


@app.command()
def main(
    model: str = typer.Option("Qwen/Qwen2.5-1.5B-Instruct", help="Base model ID or fused model dir"),
    adapter: Path | None = typer.Option(Path("adapters"), help="LoRA adapter directory (optional)"),
    test_file: Path = typer.Option(Path("data/test.jsonl"), help="Held-out test JSONL"),
    max_samples: int = typer.Option(40, help="Number of test examples to evaluate"),
    max_tokens: int = typer.Option(180, help="Max generation tokens per turn"),
) -> None:
    """Run held-out evaluation and print JSON, action, emotion, and latency metrics."""
    adapter_str = str(adapter) if adapter and (adapter / "adapter_config.json").exists() else None
    console.print(f"[cyan]Loading model={model} adapter={adapter_str}[/cyan]")
    llm, tokenizer = load(model, adapter_path=adapter_str)

    rows = [json.loads(line) for line in test_file.read_text(encoding="utf-8").splitlines()[:max_samples]]

    valid_json = 0
    action_correct = 0
    emotion_correct = 0
    target_correct = 0
    latencies: list[float] = []
    samples_preview: list[tuple[str, str, str, bool]] = []

    for row in rows:
        msgs = row["messages"]
        # Evaluate on the final assistant turn
        prompt_msgs = msgs[:-1]
        gold = json.loads(msgs[-1]["content"])

        prompt = tokenizer.apply_chat_template(
            prompt_msgs,
            tokenize=False,
            add_generation_prompt=True,
        )

        t0 = time.perf_counter()
        raw_out = generate(
            llm,
            tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=make_sampler(temp=0.0),
            verbose=False,
        )
        dt = time.perf_counter() - t0
        latencies.append(dt)

        parsed, err = parse_npc_json(raw_out)
        if parsed is not None:
            valid_json += 1
            if parsed.action == gold["action"]:
                action_correct += 1
            if parsed.emotion == gold["emotion"]:
                emotion_correct += 1
            if parsed.target == gold["target"]:
                target_correct += 1
            if len(samples_preview) < 5:
                samples_preview.append(
                    (
                        prompt_msgs[-1]["content"],
                        f"{parsed.action} ({parsed.emotion})",
                        parsed.reply,
                        parsed.action == gold["action"],
                    )
                )
        elif len(samples_preview) < 5:
            samples_preview.append(
                (prompt_msgs[-1]["content"], f"INVALID: {err}", raw_out[:80], False)
            )

    n = len(rows)
    avg_ms = (sum(latencies) / n) * 1000 if n else 0.0

    table = Table(title=f"Citta-NPC-Khmer Evaluation ({n} held-out RPG turns)")
    table.add_column("Metric", style="cyan")
    table.add_column("Score", justify="right", style="green")
    table.add_row("Valid Strict JSON", f"{valid_json}/{n} ({100*valid_json/n:.1f}%)")
    table.add_row("Action Accuracy", f"{action_correct}/{n} ({100*action_correct/n:.1f}%)")
    table.add_row("Target Accuracy", f"{target_correct}/{n} ({100*target_correct/n:.1f}%)")
    table.add_row("Emotion Accuracy", f"{emotion_correct}/{n} ({100*emotion_correct/n:.1f}%)")
    table.add_row("Avg Latency (Mac MLX)", f"{avg_ms:.0f} ms")
    console.print(table)

    preview = Table(title="Sample Predictions")
    preview.add_column("Player Input", style="white")
    preview.add_column("Predicted Action", style="cyan")
    preview.add_column("Khmer Reply", style="yellow")
    preview.add_column("Match")
    for inp, act, rep, ok in samples_preview:
        preview.add_row(inp, act, rep, "[green]OK[/green]" if ok else "[red]DIFF[/red]")
    console.print(preview)


if __name__ == "__main__":
    app()

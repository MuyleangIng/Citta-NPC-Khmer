"""MLX LoRA fine-tuning wrapper for Citta-NPC-Khmer on Apple Silicon."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import typer
from rich.console import Console

app = typer.Typer(help="Fine-tune Citta-NPC-Khmer locally with MLX LoRA.")
console = Console()


@app.command()
def main(
    model: str = typer.Option("Qwen/Qwen2.5-1.5B-Instruct", help="Hugging Face base model ID"),
    data: Path = typer.Option(Path("data"), help="Directory containing train/valid/test.jsonl"),
    adapter_path: Path = typer.Option(Path("adapters"), help="Output directory for LoRA adapters"),
    iters: int = typer.Option(300, help="Number of training iterations"),
    batch_size: int = typer.Option(4, help="Batch size"),
    learning_rate: float = typer.Option(1e-4, help="Learning rate"),
    num_layers: int = typer.Option(16, help="Number of transformer layers to apply LoRA to"),
    max_seq_length: int = typer.Option(1024, help="Maximum sequence length"),
    val_batches: int = typer.Option(15, help="Validation batches per evaluation"),
    steps_per_eval: int = typer.Option(50, help="Steps between validation evaluations"),
    steps_per_report: int = typer.Option(25, help="Steps between progress reports"),
) -> None:
    """Run MLX LoRA fine-tuning on the validated Khmer RPG dataset."""
    adapter_path.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "--model",
        model,
        "--train",
        "--data",
        str(data),
        "--adapter-path",
        str(adapter_path),
        "--iters",
        str(iters),
        "--batch-size",
        str(batch_size),
        "--learning-rate",
        str(learning_rate),
        "--num-layers",
        str(num_layers),
        "--max-seq-length",
        str(max_seq_length),
        "--val-batches",
        str(val_batches),
        "--steps-per-eval",
        str(steps_per_eval),
        "--steps-per-report",
        str(steps_per_report),
        "--mask-prompt",
    ]
    console.print(f"[bold cyan]Starting MLX LoRA training for {model}[/bold cyan]")
    console.print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    console.print(f"[bold green]Training complete! Adapters saved to {adapter_path}/[/bold green]")


if __name__ == "__main__":
    app()

"""Fuse LoRA adapter, quantize for mobile, generate HF model card, and optionally push to Hub."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import typer
from rich.console import Console

app = typer.Typer(help="Fuse, quantize, and package Citta-NPC-Khmer for mobile & Hugging Face.")
console = Console()


MODEL_CARD_TEMPLATE = """---
language:
- km
- en
license: apache-2.0
base_model: {base_model}
tags:
- khmer
- npc
- rpg
- game-ai
- roleplay
- json
- on-device
- mobile
- mlx
- gguf
pipeline_tag: text-generation
---

# Citta-NPC-Khmer

**Citta-NPC-Khmer** (ចិត្ត — *mind/heart*) is an on-device Khmer RPG NPC dialogue and structured JSON action model built for voice-interactive mobile games (Android / iOS — Unity, Godot, Flutter).

It plugs directly into the Khmer on-device voice stack:
- **Speech Input:** [`muyleanging/Sota-ASR-Khmer-26M-ONNX`](https://huggingface.co/muyleanging/Sota-ASR-Khmer-26M-ONNX)
- **NPC Brain:** `muyleanging/Citta-NPC-Khmer`
- **Speech Output:** [`muyleanging/Katha-Lite-TTS-Khmer`](https://huggingface.co/muyleanging/Katha-Lite-TTS-Khmer) / [`muyleanging/VoxPocket-v6`](https://huggingface.co/muyleanging/VoxPocket-v6)

## Output Schema

Every turn outputs strict JSON for simultaneous **TTS speech + emotion + game engine action**:

```json
{{
  "reply": "សួស្តីអ្នកដំណើរ! តើអ្នកមករកដាវបុរាណនៅប្រាសាទនេះមែនទេ?",
  "emotion": "curious",
  "action": "offer_quest",
  "target": "ancient_sword_01"
}}
```

- **Emotions (8):** `neutral`, `happy`, `curious`, `angry`, `sad`, `fearful`, `proud`, `mysterious`
- **Game Actions (11):** `none`, `offer_quest`, `complete_quest`, `open_shop`, `give_item`, `give_clue`, `heal_player`, `attack`, `flee`, `follow_player`, `end_dialogue`
- **Speech Registers:** `casual`, `polite`, `royal` (Angkor historical & modern Khmer)
- **ASR-Resilient:** Trained on spoken Khmer and light Khmer-English gaming code-mixing matching `Sota-ASR-Khmer-26M-ONNX`.

## Model Details

- **Base Model:** `{base_model}`
- **Fine-tuning:** MLX LoRA (fused into full weights + 4-bit mobile quantization)
- **Target Hardware:** Android / iOS mobile devices (Unity, Godot, Flutter via `llama.cpp` / ONNX Runtime GenAI / MLX)
"""


@app.command()
def main(
    model: str = typer.Option("Qwen/Qwen2.5-1.5B-Instruct", help="Base Hugging Face model ID"),
    adapter: Path = typer.Option(Path("adapters"), help="Trained LoRA adapter directory"),
    out_dir: Path = typer.Option(Path("dist/Citta-NPC-Khmer"), help="Output directory for fused HF model"),
    quant_dir: Path = typer.Option(Path("dist/Citta-NPC-Khmer-4bit"), help="Output directory for 4-bit MLX model"),
    export_gguf: bool = typer.Option(False, help="Use mlx_lm built-in GGUF export (Llama/Mistral only; use llama.cpp for Qwen2)"),
    push_repo: str | None = typer.Option(None, help="Optional HF repo ID to upload (e.g. muyleanging/Citta-NPC-Khmer)"),
) -> None:
    """Fuse LoRA weights, create 4-bit quantized build + GGUF, write README.md, and optionally push."""
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    # 1. Fuse LoRA into full safetensors HF directory (and optional GGUF)
    fuse_cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "fuse",
        "--model",
        model,
        "--adapter-path",
        str(adapter),
        "--save-path",
        str(out_dir),
    ]
    if export_gguf:
        fuse_cmd.extend(["--export-gguf", "--gguf-path", "citta-npc-khmer.gguf"])

    console.print("[bold cyan]1/3 Fusing LoRA weights into Hugging Face format...[/bold cyan]")
    subprocess.run(fuse_cmd, check=True)

    # 2. Quantize fused model to 4-bit for ultra-compact Apple/MLX inference
    console.print("[bold cyan]2/3 Creating 4-bit quantized model...[/bold cyan]")
    quant_cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "convert",
        "--hf-path",
        str(out_dir),
        "--mlx-path",
        str(quant_dir),
        "-q",
        "--q-bits",
        "4",
    ]
    subprocess.run(quant_cmd, check=True)

    # 3. Write Model Card README.md to both dirs
    console.print("[bold cyan]3/3 Writing Hugging Face Model Card...[/bold cyan]")
    card = MODEL_CARD_TEMPLATE.format(base_model=model)
    (out_dir / "README.md").write_text(card, encoding="utf-8")
    (quant_dir / "README.md").write_text(card, encoding="utf-8")

    console.print(f"[bold green]Export complete![/bold green]")
    console.print(f"  Fused HF model (+ GGUF): {out_dir}")
    console.print(f"  4-bit quantized model:   {quant_dir}")

    if push_repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=push_repo, exist_ok=True)
        console.print(f"[bold cyan]Uploading {out_dir} -> https://huggingface.co/{push_repo}[/bold cyan]")
        api.upload_folder(folder_path=str(out_dir), repo_id=push_repo)
        console.print(f"[bold green]Uploaded to https://huggingface.co/{push_repo}[/bold green]")


if __name__ == "__main__":
    app()

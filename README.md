# Citta-NPC-Khmer (ចិត្ត)

![Figure 1. How Citta-NPC-Khmer learns, and how it runs inside your Khmer game](assets/citta-npc-khmer-architecture.png)

**On-device Khmer RPG NPC Dialogue & Structured JSON Action LLM** built for indie voice-interactive games (Mobile Android/iOS — Unity, Godot, Flutter, and Apple Silicon MLX).

- **Hugging Face (Fused Safetensors, 2.9 GB):** [`muyleanging/Citta-NPC-Khmer`](https://huggingface.co/muyleanging/Citta-NPC-Khmer)
- **Hugging Face (Mobile GGUF `Q4_K_M`, 940 MB — Unity / Godot / Flutter / Android / iOS):** [`muyleanging/Citta-NPC-Khmer-GGUF`](https://huggingface.co/muyleanging/Citta-NPC-Khmer-GGUF)
- **Hugging Face (Apple Silicon MLX 4-bit, 839 MB):** [`muyleanging/Citta-NPC-Khmer-4bit`](https://huggingface.co/muyleanging/Citta-NPC-Khmer-4bit)

---

## The Core Idea: Offline Voice-Interactive Khmer NPCs for Indie Games

Traditional RPG NPCs use fixed, scripted dialog trees. Cloud LLMs add latency, API costs, and break offline mobile play. **Citta-NPC-Khmer** solves this by acting as a tiny, fine-tuned on-device **NPC Brain** that plugs directly between on-device Khmer speech models:

```text
Player Voice (Khmer / Code-Mixed)
       │
       ▼
muyleanging/Sota-ASR-Khmer-26M-ONNX      (Ears: On-device Khmer Speech-to-Text)
       │
       ▼
muyleanging/Citta-NPC-Khmer              (Brain: NPC Dialogue + Emotion + Game Action JSON)
       │
       ├──► reply + emotion ──► muyleanging/Katha-Lite-TTS-Khmer / VoxPocket-v6  (Mouth: Expressive Khmer Voice)
       └──► action + target ──► Game Engine (Unity / Godot / Flutter: Quest, Shop, Heal, Combat, Follow)
```

### Strict Game Engine Output Contract

Every NPC turn outputs strict JSON so your game engine drives **voice, facial expression, and gameplay state** in a single pass:

```json
{
  "reply": "សួស្តីអ្នកដំណើរ! តើអ្នកមករកដាវបុរាណនៅប្រាសាទនេះមែនទេ?",
  "emotion": "curious",
  "action": "offer_quest",
  "target": "ancient_sword_01"
}
```

- **8 Emotions:** `neutral`, `happy`, `curious`, `angry`, `sad`, `fearful`, `proud`, `mysterious`
- **11 Game Actions:** `none`, `offer_quest`, `complete_quest`, `open_shop`, `give_item`, `give_clue`, `heal_player`, `attack`, `flee`, `follow_player`, `end_dialogue`
- **3 Khmer Speech Registers:** `casual` (ឯង/ខ្ញុំ), `polite` (អ្នក/ខ្ញុំបាទ), `royal` (ព្រះអង្គ/យើង)
- **ASR-Resilient:** Trained on spoken Khmer, missing spaces, and light Khmer-English gaming code-mixing (e.g., `មាន quest អីអត់?`, `ជួយ heal ខ្ញុំផង`).

---

## Evaluation Results

Trained via MLX LoRA on `Qwen/Qwen2.5-1.5B-Instruct` (`1,200` validated Cambodian/Angkor RPG dialogues across 10 archetypes, 200 iterations, final `val_loss = 0.012`):

| Metric (40 Held-Out RPG Turns) | Score |
| :--- | :---: |
| **Valid Strict JSON** | **100.0%** (40/40) |
| **Emotion Accuracy** | **92.5%** (37/40) |
| **Action Accuracy** | **87.5%** (35/40) |
| **Target Accuracy** | **87.5%** (35/40) |
| **4-bit Model Size** | **839 MB** |

---

## Quickstart

```bash
# Install environment (Python 3.12 + Apple Silicon MLX)
uv sync --python 3.12

# 1. Generate & validate Khmer RPG dataset
uv run python -m citta_npc.dataset --out data --num-samples 1200

# 2. Benchmark Khmer tokenizer efficiency on candidate base models
uv run python -m citta_npc.benchmark_tokenizer

# 3. Fine-tune LoRA locally on Apple Silicon (MLX)
uv run python -m citta_npc.train --model Qwen/Qwen2.5-1.5B-Instruct --iters 200 --max-seq-length 1024

# 4. Evaluate JSON validity, action/emotion accuracy, and latency
uv run python -m citta_npc.evaluate --model Qwen/Qwen2.5-1.5B-Instruct --adapter adapters

# 5. Fuse adapter & create 4-bit quantized build
uv run python -m citta_npc.export --model Qwen/Qwen2.5-1.5B-Instruct --adapter adapters

# 6. Playtest locally in your browser (10 Khmer NPCs + live HP/Quest controls)
uv run python -m citta_npc.web --port 8765

# Or chat directly in the terminal
uv run python -m citta_npc.chat --npc elder
```

## Indie Game Engine Integration (Unity / Godot / Flutter)

Download **`citta-npc-khmer-q4_k_m.gguf`** (940 MB) from [`muyleanging/Citta-NPC-Khmer-GGUF`](https://huggingface.co/muyleanging/Citta-NPC-Khmer-GGUF) and load it offline with `llama.cpp` bindings:

- **Unity (Android / iOS / PC):** Use [`LLMUnity`](https://github.com/undreamai/LLMUnity) and parse the returned JSON with `JsonUtility.FromJson<NPCResponse>(rawJson)`.
- **Godot 4:** Use `godot-llama-cpp` / `NobodyWho` and parse with `JSON.parse_string(raw_json)`.
- **Flutter (Android / iOS):** Use `llama_cpp_dart` / `fllama` and parse with `jsonDecode(rawJson)`.

### Example Unity C# Dispatcher

```csharp
[System.Serializable]
public class NPCResponse {
    public string reply;
    public string emotion;
    public string action;
    public string target;
}

void HandleNPCOutput(string rawJson) {
    var res = JsonUtility.FromJson<NPCResponse>(rawJson);
    ttsPlayer.SpeakKhmer(res.reply, res.emotion); // Katha-Lite-TTS-Khmer
    npcAnimator.SetEmotion(res.emotion);          // happy, angry, curious, fearful...

    switch (res.action) {
        case "offer_quest":    questSystem.Offer(res.target); break;
        case "complete_quest": questSystem.Complete(res.target); break;
        case "open_shop":      shopUI.Open(res.target); break;
        case "heal_player":    player.RestoreHP(100); break;
        case "give_item":      inventory.Add(res.target); break;
        case "give_clue":      journal.AddClue(res.target); break;
        case "attack":         npcAI.EnterCombat(); break;
        case "flee":           npcAI.FleeTo(res.target); break;
        case "follow_player":  npcAI.FollowPlayer(); break;
        case "end_dialogue":   dialogueUI.Close(); break;
    }
}
```

## License

Copyright 2026 **Ing Muyleang**.

Licensed under the **Apache License, Version 2.0** (the "License"); you may not use this project except in compliance with the License. You may obtain a copy of the License in the [`LICENSE`](./LICENSE) file or at:

http://www.apache.org/licenses/LICENSE-2.0

- **Commercial use:** Allowed (free for indie & commercial games)
- **Modification & distribution:** Allowed with attribution & license notice
- **Base model:** Fine-tuned from `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0)

"""Local RPG Playtest Web UI for Citta-NPC-Khmer (zero extra deps, Metal MLX)."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import typer
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler
from rich.console import Console

from citta_npc.dataset import ARCHETYPES
from citta_npc.schema import NPCContext, build_system_prompt, parse_npc_json

app = typer.Typer(help="Launch local web UI to playtest Citta-NPC-Khmer.")
console = Console()

QUICK_PROMPTS: dict[str, list[str]] = {
    "elder": [
        "សួស្តីតាសុខ មានបេសកកម្មអីឱ្យខ្ញុំធ្វើអត់?",
        "តា ខ្ញុំមិនស្គាល់ផ្លូវទេ មានផែនទីអត់?",
        "តា ខ្ញុំរកដាវបុរាណឃើញហើយ!",
        "លាហើយតា ខ្ញុំទៅសិនហើយ",
    ],
    "merchant": [
        "សួស្តីបងស្រី មានអីលក់ខ្លះ?",
        "សុំទិញ potion មួយ",
        "បងមានរឿងអីឱ្យខ្ញុំជួយអត់?",
        "ដាក់លុយមក ខ្ញុំមកប្លន់!",
    ],
    "monk": [
        "ថ្វាយបង្គំព្រះគ្រូ",
        "ព្រះគ្រូមានកិច្ចការអ្វីឱ្យខ្ញុំជួយទេ?",
        "តើទ្វារសម្ងាត់នៅត្រង់ណាព្រះគ្រូ?",
        "សុំខ្សែគាថាការពារខ្លួនមួយ",
    ],
    "warrior": [
        "មេទ័ព មានបេសកកម្មអីទេ?",
        "តើយក្សក្រហមមានចំណុចខ្សោយអី?",
        "មេទ័ព ជួយទៅជាមួយខ្ញុំវាយយក្សផង",
        "មេទ័ព ខ្ញុំកម្ចាត់ពួកយក្សឈ្លបអស់ហើយ",
    ],
    "naga": [
        "គោរពនាគរាជ",
        "តើទីសក្ការៈក្រោមទឹកនៅឯណា?",
        "នាគរាជ ចេះលេងហ្គេមអត់?",
    ],
    "yeak": [
        "ហេ យក្សអាក្រក់ ចេញពីផ្លូវទៅ!",
        "ត្រៀមខ្លួនប្រយុទ្ធទៅ!",
        "មើលនេះ! ភ្លើងពិសិដ្ឋពីប្រាសាទបាយ័ន!",
    ],
    "scout": [
        "ដារ៉ា មកតាមខ្ញុំ យើងទៅរកទូកជាមួយគ្នា",
        "ដារ៉ា ឯងឃើញទូកបាត់នៅម្តុំណា?",
    ],
    "healer": [
        "ជួយ heal ខ្ញុំផងគ្រូពេទ្យ ខ្ញុំរបួសធ្ងន់ហើយ",
        "គ្រូពេទ្យ មានឱសថអីត្រូវការខ្ញុំជួយរកទេ?",
    ],
    "blacksmith": [
        "ចង់ទិញដាវថ្មីមួយ",
        "ជាងដែក មានការងារអីឱ្យខ្ញុំជួយទេ?",
        "នេះរ៉ែដែកពិសេសដែលបងចង់បាន",
    ],
    "bard": [
        "តាគង់ ដឹងរឿងអាថ៌កំបាំងប្រាសាទទេ?",
        "លាហើយតាគង់ ចាំថ្ងៃក្រោយមកស្តាប់ចាប៉ីទៀត",
    ],
}

NPC_ICONS: dict[str, str] = {
    "elder": "👴",
    "merchant": "🛍️",
    "monk": "🪷",
    "warrior": "⚔️",
    "naga": "🐉",
    "yeak": "👹",
    "scout": "🧭",
    "healer": "🌿",
    "blacksmith": "⚒️",
    "bard": "🎸",
}

HTML_PAGE = """<!DOCTYPE html>
<html lang="km">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Citta-NPC-Khmer — RPG Playtest Studio</title>
<style>
  :root {
    --bg: #0f1117;
    --panel: #171a23;
    --panel2: #1f2430;
    --border: #2a3040;
    --text: #eef1f7;
    --muted: #9aa4b8;
    --gold: #eab308;
    --accent: #38bdf8;
    --green: #22c55e;
    --red: #ef4444;
    --purple: #a855f7;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Noto Sans Khmer", "Khmer OS Battambang", sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: grid;
    grid-template-columns: 280px 1fr 310px;
    overflow: hidden;
  }
  .sidebar, .inspector {
    background: var(--panel);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    overflow-y: auto;
    padding: 16px;
    gap: 12px;
  }
  .inspector {
    border-right: none;
    border-left: 1px solid var(--border);
  }
  h1 {
    font-size: 16px;
    margin: 0;
    color: var(--gold);
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .npc-list { display: flex; flex-direction: column; gap: 6px; }
  .npc-btn {
    display: flex;
    align-items: center;
    gap: 10px;
    width: 100%;
    text-align: left;
    background: var(--panel2);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 9px 10px;
    border-radius: 10px;
    cursor: pointer;
    transition: border-color 0.15s, background 0.15s;
  }
  .npc-btn:hover { border-color: var(--accent); }
  .npc-btn.active { border-color: var(--gold); background: #262319; }
  .npc-icon { font-size: 20px; }
  .npc-name { font-weight: 600; font-size: 13px; }
  .npc-role { font-size: 11px; color: var(--muted); }
  .main {
    display: flex;
    flex-direction: column;
    height: 100vh;
    min-width: 0;
  }
  .topbar {
    padding: 14px 20px;
    border-bottom: 1px solid var(--border);
    background: var(--panel);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    background: var(--panel2);
    border: 1px solid var(--border);
    color: var(--accent);
  }
  .badge.gold { color: var(--gold); border-color: #5c4b15; }
  .badge.green { color: var(--green); border-color: #164e2b; }
  .badge.red { color: var(--red); border-color: #5c1919; }
  .badge.purple { color: var(--purple); border-color: #4c1d6e; }
  .chat-log {
    flex: 1;
    overflow-y: auto;
    padding: 20px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .msg {
    max-width: 82%;
    padding: 12px 14px;
    border-radius: 14px;
    line-height: 1.55;
    font-size: 14px;
  }
  .msg.user {
    align-self: flex-end;
    background: #1d3557;
    border: 1px solid #2b4c7e;
  }
  .msg.npc {
    align-self: flex-start;
    background: var(--panel2);
    border: 1px solid var(--border);
  }
  .meta-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 6px;
    align-items: center;
  }
  .latency { font-size: 11px; color: var(--muted); margin-left: auto; }
  .quick-bar {
    padding: 8px 20px;
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    border-top: 1px solid var(--border);
    background: var(--panel);
  }
  .chip {
    background: var(--panel2);
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 999px;
    padding: 5px 11px;
    font-size: 12px;
    cursor: pointer;
  }
  .chip:hover { border-color: var(--gold); }
  .composer {
    padding: 12px 20px;
    background: var(--panel);
    border-top: 1px solid var(--border);
    display: flex;
    gap: 8px;
  }
  .composer input {
    flex: 1;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 14px;
    color: var(--text);
    font-size: 14px;
    outline: none;
  }
  .composer input:focus { border-color: var(--gold); }
  .btn {
    background: var(--gold);
    color: #111;
    border: none;
    border-radius: 10px;
    padding: 10px 16px;
    font-weight: 700;
    cursor: pointer;
  }
  .btn:disabled { opacity: 0.5; cursor: not-allowed; }
  .btn.secondary {
    background: var(--panel2);
    color: var(--text);
    border: 1px solid var(--border);
    font-weight: 600;
    padding: 7px 12px;
    font-size: 12px;
  }
  .card {
    background: var(--panel2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .card h3 { margin: 0; font-size: 12px; text-transform: uppercase; color: var(--muted); letter-spacing: 0.04em; }
  label { font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; }
  select, input[type=range] { width: 100%; }
  select {
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 8px;
    font-size: 12px;
  }
  pre {
    margin: 0;
    font-size: 11px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px;
    overflow-x: auto;
    color: #93c5fd;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .event-item {
    font-size: 12px;
    padding: 6px 8px;
    background: var(--bg);
    border-left: 3px solid var(--gold);
    border-radius: 4px;
  }
</style>
</head>
<body>
  <aside class="sidebar">
    <div>
      <h1>🏛️ Citta-NPC-Khmer</h1>
      <div class="sub">On-Device 4-bit Khmer RPG Brain</div>
    </div>
    <div id="npcList" class="npc-list"></div>
  </aside>

  <main class="main">
    <div class="topbar">
      <div>
        <strong id="activeTitle">តា សុខ</strong>
        <span id="activeMeta" class="sub" style="margin-left:8px;"></span>
      </div>
      <div style="display:flex;gap:8px;align-items:center;">
        <span id="registerBadge" class="badge gold">polite</span>
        <button class="btn secondary" onclick="resetChat()">Reset Chat</button>
      </div>
    </div>

    <div id="chatLog" class="chat-log"></div>
    <div id="quickBar" class="quick-bar"></div>

    <form class="composer" onsubmit="sendMessage(event)">
      <input id="userInput" type="text" placeholder="និយាយជាមួយ NPC ជាភាសាខ្មែរ... (Type in Khmer)" autocomplete="off" />
      <button id="sendBtn" class="btn" type="submit">Send</button>
    </form>
  </main>

  <aside class="inspector">
    <div class="card">
      <h3>Runtime Game State</h3>
      <label>Player HP <strong id="hpVal">100</strong></label>
      <input id="hpSlider" type="range" min="5" max="100" value="100" oninput="document.getElementById('hpVal').textContent=this.value" />
      <label>Quest Status</label>
      <select id="questStatus">
        <option value="none">none</option>
        <option value="available" selected>available</option>
        <option value="in_progress">in_progress</option>
        <option value="ready_to_complete">ready_to_complete</option>
        <option value="completed">completed</option>
      </select>
    </div>

    <div class="card">
      <h3>Latest Raw JSON</h3>
      <pre id="rawJson">{ "waiting": true }</pre>
    </div>

    <div class="card" style="flex:1;overflow-y:auto;">
      <h3>Game Engine Events</h3>
      <div id="eventLog" style="display:flex;flex-direction:column;gap:6px;">
        <div class="sub">Triggered Unity/Godot actions appear here.</div>
      </div>
    </div>
  </aside>

<script>
let NPCS = {};
let activeKey = "elder";
let history = [];

async function init() {
  const res = await fetch("/api/npcs");
  NPCS = await res.json();
  renderSidebar();
  selectNpc("elder");
}

function renderSidebar() {
  const el = document.getElementById("npcList");
  el.innerHTML = "";
  for (const [key, npc] of Object.entries(NPCS)) {
    const btn = document.createElement("button");
    btn.className = "npc-btn" + (key === activeKey ? " active" : "");
    btn.onclick = () => selectNpc(key);
    btn.innerHTML = `<span class="npc-icon">${npc.icon}</span>
      <div><div class="npc-name">${npc.ctx.name}</div>
      <div class="npc-role">${npc.ctx.role} · ${npc.ctx.location}</div></div>`;
    el.appendChild(btn);
  }
}

function selectNpc(key) {
  activeKey = key;
  history = [];
  const npc = NPCS[key];
  document.getElementById("activeTitle").textContent = `${npc.icon} ${npc.ctx.name}`;
  document.getElementById("activeMeta").textContent = `${npc.ctx.role} — ${npc.ctx.location}`;
  document.getElementById("registerBadge").textContent = npc.ctx.speech_register;
  document.getElementById("hpSlider").value = npc.ctx.player_hp;
  document.getElementById("hpVal").textContent = npc.ctx.player_hp;
  document.getElementById("questStatus").value = npc.ctx.quest_status;
  document.getElementById("chatLog").innerHTML = "";
  renderSidebar();
  renderQuickPrompts(npc.quick_prompts || []);
}

function renderQuickPrompts(prompts) {
  const bar = document.getElementById("quickBar");
  bar.innerHTML = "";
  for (const p of prompts) {
    const b = document.createElement("button");
    b.className = "chip";
    b.textContent = p;
    b.onclick = () => {
      document.getElementById("userInput").value = p;
      sendMessage(new Event("submit"));
    };
    bar.appendChild(b);
  }
}

function resetChat() {
  history = [];
  document.getElementById("chatLog").innerHTML = "";
}

function appendUser(text) {
  const log = document.getElementById("chatLog");
  const div = document.createElement("div");
  div.className = "msg user";
  div.textContent = text;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

function appendNpc(data) {
  const log = document.getElementById("chatLog");
  const div = document.createElement("div");
  div.className = "msg npc";
  if (data.parsed) {
    const p = data.parsed;
    const actColor = p.action === "attack" ? "red" : (p.action === "none" ? "" : "green");
    div.innerHTML = `<div class="meta-row">
      <span class="badge purple">${p.emotion}</span>
      <span class="badge ${actColor}">action: ${p.action}${p.target ? " → " + p.target : ""}</span>
      <span class="latency">${data.latency_ms} ms</span>
    </div>
    <div>${p.reply}</div>`;
    if (p.action !== "none") {
      const ev = document.getElementById("eventLog");
      const item = document.createElement("div");
      item.className = "event-item";
      item.innerHTML = `<strong>${NPCS[activeKey].ctx.name}</strong> → <code>${p.action}</code>` +
        (p.target ? ` (<code>${p.target}</code>)` : "");
      ev.prepend(item);
    }
  } else {
    div.innerHTML = `<div class="meta-row"><span class="badge red">Parse Error</span>
      <span class="latency">${data.latency_ms} ms</span></div><div>${data.raw}</div>`;
  }
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
  document.getElementById("rawJson").textContent = data.parsed
    ? JSON.stringify(data.parsed, null, 2)
    : data.raw;
}

async function sendMessage(e) {
  e.preventDefault();
  const input = document.getElementById("userInput");
  const btn = document.getElementById("sendBtn");
  const text = input.value.trim();
  if (!text) return;
  input.value = "";
  btn.disabled = true;
  appendUser(text);

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        npc: activeKey,
        message: text,
        history: history,
        player_hp: Number(document.getElementById("hpSlider").value),
        quest_status: document.getElementById("questStatus").value,
      }),
    });
    const data = await res.json();
    history.push({ role: "user", content: text });
    history.push({ role: "assistant", content: data.raw });
    appendNpc(data);
  } catch (err) {
    appendNpc({ parsed: null, raw: String(err), latency_ms: 0 });
  } finally {
    btn.disabled = false;
    input.focus();
  }
}

init();
</script>
</body>
</html>
"""


class ModelEngine:
    def __init__(self, model_path: str, adapter_path: str | None = None) -> None:
        self.lock = threading.Lock()
        console.print(f"[cyan]Loading {model_path} into Apple Silicon MLX...[/cyan]")
        self.llm, self.tokenizer = load(model_path, adapter_path=adapter_path)
        console.print("[bold green]Model loaded and ready![/bold green]")

    def chat(
        self,
        npc_key: str,
        message: str,
        history: list[dict[str, str]],
        player_hp: int,
        quest_status: str,
    ) -> dict[str, Any]:
        base = ARCHETYPES[npc_key].model_dump()
        base["player_hp"] = player_hp
        base["quest_status"] = quest_status
        ctx = NPCContext.model_validate(base)

        messages = [{"role": "system", "content": build_system_prompt(ctx)}]
        messages.extend(history[-6:])
        messages.append({"role": "user", "content": message})

        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        with self.lock:
            t0 = time.perf_counter()
            raw = generate(
                self.llm,
                self.tokenizer,
                prompt=prompt,
                max_tokens=180,
                sampler=make_sampler(temp=0.0),
                verbose=False,
            )
            ms = int((time.perf_counter() - t0) * 1000)

        parsed, err = parse_npc_json(raw)
        return {
            "raw": raw,
            "parsed": parsed.model_dump() if parsed else None,
            "error": err,
            "latency_ms": ms,
        }


def make_handler(engine: ModelEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/?"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/npcs":
                data = {
                    k: {
                        "icon": NPC_ICONS.get(k, "🧑"),
                        "ctx": v.model_dump(),
                        "quick_prompts": QUICK_PROMPTS.get(k, []),
                    }
                    for k, v in ARCHETYPES.items()
                }
                self._send_json(data)
            else:
                self._send_json({"error": "not found"}, status=404)

        def do_POST(self) -> None:
            if self.path != "/api/chat":
                self._send_json({"error": "not found"}, status=404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            result = engine.chat(
                npc_key=body["npc"],
                message=body["message"],
                history=body.get("history", []),
                player_hp=int(body.get("player_hp", 100)),
                quest_status=body.get("quest_status", "available"),
            )
            self._send_json(result)

    return Handler


@app.command()
def main(
    model: str = typer.Option("dist/Citta-NPC-Khmer-4bit", help="Model path or HF ID"),
    adapter: Path | None = typer.Option(None, help="Optional LoRA adapter path"),
    host: str = typer.Option("127.0.0.1", help="Host to bind"),
    port: int = typer.Option(8765, help="Port to bind"),
) -> None:
    """Start the local RPG playtest web UI."""
    adapter_str = str(adapter) if adapter and (adapter / "adapter_config.json").exists() else None
    engine = ModelEngine(model_path=model, adapter_path=adapter_str)
    server = ThreadingHTTPServer((host, port), make_handler(engine))
    console.print(f"[bold green]Playtest UI running at http://{host}:{port}[/bold green]")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    app()

"""
Minimal local chat server for instruction-tuned nanochat checkpoints.

Standard library + torch only, so it runs in the training venv without
installing FastAPI or Flask:

    .venv/bin/python -m scripts.serve_chat \
        --model rl:d24a64r12:466 --model sft:d24a64r12:467 --port 8000

Each `--model` is `source:model_tag[:step]` where source is one of
sft|rl|base. Several checkpoints can be served from one process and the web
page switches between them, which is the quickest way to eyeball an SFT -> RL
delta on the same prompt.

Endpoints:
    GET  /         tiny HTML chat page for manual testing
    GET  /health   served checkpoints and their metadata
    POST /chat     {"model": "rl", "messages": [{"role": "user", "content": "..."}],
                    "max_tokens": 256, "temperature": 0.6, "top_k": 50} -> reply

The server is stateless: the client keeps the transcript and sends it back each
turn. Only one generation runs at a time per checkpoint.
"""
import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Tuple

from nanochat.checkpoint_manager import find_last_step, load_model
from nanochat.common import autodetect_device_type, compute_init, get_base_dir
from nanochat.engine import Engine

CHECKPOINT_DIRS = {"base": "base_checkpoints", "sft": "chatsft_checkpoints", "rl": "chatrl_checkpoints"}

# Filled in by main(); the HTTP handler has no other way to reach them.
SERVED: Dict[str, Dict] = {}  # model key -> {engine, tokenizer, meta, lock}

INDEX_HTML = """<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>nanochat chat</title>
<style>
  body { font-family: -apple-system, "PingFang SC", sans-serif; max-width: 900px; margin: 32px auto; padding: 0 16px; color: #222; }
  h1 { font-size: 20px; margin-bottom: 4px; }
  .meta { color: #666; font-size: 13px; }
  .row { display: flex; gap: 16px; align-items: center; margin: 12px 0; flex-wrap: wrap; font-size: 14px; }
  select, input[type=number] { padding: 4px; font-size: 14px; }
  input[type=number] { width: 76px; }
  textarea { width: 100%; height: 90px; font-size: 15px; padding: 10px; box-sizing: border-box; }
  button { padding: 8px 18px; font-size: 15px; cursor: pointer; }
  button:disabled { cursor: progress; opacity: .6; }
  .turn { border-left: 3px solid #d9e2ec; padding: 6px 12px; margin: 10px 0; }
  .turn.user { border-color: #7fb3d5; }
  .turn.assistant { border-color: #f0b27a; background: #fdf8f3; }
  .who { font-size: 12px; color: #777; margin-bottom: 4px; }
  .body { white-space: pre-wrap; word-break: break-word; font-size: 15px; line-height: 1.55; }
  .stats { color: #888; font-size: 12px; margin-top: 4px; }
</style>
</head>
<body>
<h1>nanochat chat</h1>
<p class="meta" id="meta">loading...</p>
<div class="row">
  <label>模型 <select id="model"></select></label>
  <label>max_tokens <input id="max_tokens" type="number" value="256"></label>
  <label>temperature <input id="temperature" type="number" value="0.6" step="0.1"></label>
  <label>top_k <input id="top_k" type="number" value="50"></label>
  <button id="clear">清空对话</button>
</div>
<div id="log"></div>
<textarea id="prompt" placeholder="输入问题，Enter 发送（Shift+Enter 换行）"></textarea>
<div class="row"><button id="send">发送</button><span class="meta" id="status"></span></div>
<script>
let history = [];
const el = id => document.getElementById(id);

async function loadHealth() {
  const j = await (await fetch('/health')).json();
  const sel = el('model');
  sel.innerHTML = '';
  for (const m of j.models) {
    const o = document.createElement('option');
    o.value = m.key;
    o.textContent = m.key + ' (step ' + m.step + ')';
    sel.appendChild(o);
  }
  el('meta').textContent = '已加载 ' + j.models.length + ' 个 checkpoint，共 ' +
    j.models.map(m => m.key + '=' + m.params).join(' | ') + ' 参数';
}

function render() {
  const log = el('log');
  log.innerHTML = '';
  for (const m of history) {
    const d = document.createElement('div');
    d.className = 'turn ' + m.role;
    const who = document.createElement('div');
    who.className = 'who';
    who.textContent = m.role === 'user' ? '你' : '模型';
    const body = document.createElement('div');
    body.className = 'body';
    body.textContent = m.content;
    d.appendChild(who);
    d.appendChild(body);
    log.appendChild(d);
  }
}

async function send() {
  const prompt = el('prompt').value.trim();
  if (!prompt) return;
  el('prompt').value = '';
  history.push({role: 'user', content: prompt});
  render();
  el('send').disabled = true;
  el('status').textContent = '生成中...';
  const t0 = performance.now();
  try {
    const r = await fetch('/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        model: el('model').value,
        messages: history,
        max_tokens: parseInt(el('max_tokens').value, 10),
        temperature: parseFloat(el('temperature').value),
        top_k: parseInt(el('top_k').value, 10)
      })
    });
    const j = await r.json();
    if (j.error) throw new Error(j.error);
    history.push({role: 'assistant', content: j.reply});
    render();
    el('status').textContent = (j.completion_tokens + ' tokens | ' +
      ((performance.now() - t0) / 1000).toFixed(1) + ' s | ' + j.tokens_per_second + ' tok/s');
  } catch (e) {
    el('status').textContent = '出错：' + e.message;
  } finally {
    el('send').disabled = false;
  }
}

el('send').addEventListener('click', send);
el('clear').addEventListener('click', () => { history = []; render(); el('status').textContent = ''; });
el('prompt').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
});
loadHealth();
</script>
</body>
</html>
"""


def parse_model_spec(spec: str) -> Tuple[str, str, int]:
    parts = spec.split(":")
    if len(parts) < 2:
        raise ValueError(f"--model expects source:model_tag[:step], got {spec!r}")
    source = parts[0]
    if source not in CHECKPOINT_DIRS:
        raise ValueError(f"unknown source {source!r}, expected one of {sorted(CHECKPOINT_DIRS)}")
    tag = parts[1]
    if len(parts) > 2:
        step = int(parts[2])
    else:
        step = find_last_step(os.path.join(get_base_dir(), CHECKPOINT_DIRS[source], tag))
    key = source if spec.count(":") == 1 else f"{source}@{step}"
    return key, source, tag, step


def build_prompt_ids(tokenizer, messages: List[Dict]) -> List[int]:
    bos = tokenizer.get_bos_token_id()
    user_start, user_end = tokenizer.encode_special("<|user_start|>"), tokenizer.encode_special("<|user_end|>")
    assistant_start, assistant_end = tokenizer.encode_special("<|assistant_start|>"), tokenizer.encode_special("<|assistant_end|>")

    tokens = [bos]
    for message in messages:
        role = message.get("role")
        content = str(message.get("content", ""))
        if role == "user":
            tokens.append(user_start)
            tokens.extend(tokenizer.encode(content))
            tokens.append(user_end)
        elif role == "assistant":
            tokens.append(assistant_start)
            tokens.extend(tokenizer.encode(content))
            tokens.append(assistant_end)
        elif role == "system":
            # nanochat has no system slot; fold it into the first user turn instead.
            tokens.append(user_start)
            tokens.extend(tokenizer.encode(content))
            tokens.append(user_end)
        else:
            raise ValueError(f"unknown role {role!r}")
    tokens.append(assistant_start)
    return tokens


def run_generation(model_key: str, messages: List[Dict], max_tokens: int, temperature: float, top_k: int, seed: int) -> Dict:
    entry = SERVED[model_key]
    tokenizer, engine = entry["tokenizer"], entry["engine"]
    assistant_end = tokenizer.encode_special("<|assistant_end|>")
    bos = tokenizer.get_bos_token_id()

    prompt_ids = build_prompt_ids(tokenizer, messages)
    max_tokens = max(1, min(max_tokens, 1024))
    started = time.time()
    completion: List[int] = []
    for token_column, _token_masks in engine.generate(
        prompt_ids,
        num_samples=1,
        max_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        seed=seed,
    ):
        token = token_column[0]
        if token in (assistant_end, bos):
            break
        completion.append(token)
    elapsed = time.time() - started

    return {
        "model": model_key,
        "reply": tokenizer.decode(completion) if completion else "",
        "prompt_tokens": len(prompt_ids),
        "completion_tokens": len(completion),
        "seconds": round(elapsed, 2),
        "tokens_per_second": round(len(completion) / elapsed, 1) if elapsed > 0 else 0.0,
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        print("[serve] " + fmt % args, flush=True)

    def send_body(self, code: int, body: bytes, content_type: str):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, code: int, payload: Dict):
        self.send_body(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send_body(200, INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/health":
            self.send_json(200, {"models": [entry["meta"] for entry in SERVED.values()]})
        else:
            self.send_json(404, {"error": "not found", "paths": ["/", "/health", "POST /chat"]})

    def do_POST(self):
        if self.path != "/chat":
            self.send_json(404, {"error": "not found", "paths": ["/", "/health", "POST /chat"]})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            model_key = str(payload.get("model") or next(iter(SERVED)))
            messages = payload.get("messages") or []
            max_tokens = int(payload.get("max_tokens", 256))
            temperature = float(payload.get("temperature", 0.6))
            top_k = int(payload.get("top_k", 50))
            seed = int(payload.get("seed", 42))
            if model_key not in SERVED:
                raise ValueError(f"unknown model {model_key!r}, served: {sorted(SERVED)}")
            if not isinstance(messages, list) or not messages:
                raise ValueError("messages must be a non-empty list")
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.send_json(400, {"error": f"bad request: {exc}"})
            return

        lock = SERVED[model_key]["lock"]
        with lock:
            try:
                result = run_generation(model_key, messages, max_tokens, temperature, top_k, seed)
            except Exception as exc:  # keep the server alive, surface the error to the caller
                self.send_json(500, {"error": f"generation failed: {exc}"})
                return
        self.send_json(200, result)


def main():
    parser = argparse.ArgumentParser(description="Serve instruction-tuned nanochat checkpoints over HTTP")
    parser.add_argument("--model", action="append", default=[], help="source:model_tag[:step], repeatable")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    specs = args.model or ["rl:d24a64r12:466"]
    parsed = [parse_model_spec(spec) for spec in specs]
    # A single checkpoint is the common case; keep the key short ("rl") then.
    keys = [p[0] for p in parsed]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"duplicate model keys: {keys}")

    device_type = autodetect_device_type()
    _ddp, _rank, _local_rank, _world_size, device = compute_init(device_type)

    for key, source, tag, step in parsed:
        model, tokenizer, _meta = load_model(source, device, phase="eval", model_tag=tag, step=step)
        model.eval()
        SERVED[key] = {
            "engine": Engine(model, tokenizer),
            "tokenizer": tokenizer,
            "lock": threading.Lock(),
            "meta": {
                "key": key,
                "source": source,
                "model_tag": tag,
                "step": step,
                "params": sum(p.numel() for p in model.parameters()),
                "config": {
                    "sequence_len": model.config.sequence_len,
                    "vocab_size": model.config.vocab_size,
                    "n_layer": model.config.n_layer,
                    "n_head": model.config.n_head,
                    "n_kv_head": model.config.n_kv_head,
                    "n_embd": model.config.n_embd,
                },
            },
        }
        print(f"[serve] loaded {key} <- {source}/{tag}/step {step}", flush=True)

    print(f"[serve] listening on http://{args.host}:{args.port}", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()

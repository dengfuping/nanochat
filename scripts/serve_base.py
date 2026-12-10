"""
Minimal local inference server for a nanochat base checkpoint.

Uses only the Python standard library plus torch, so it runs in the training
venv without installing FastAPI or Flask:

    .venv/bin/python -m scripts.serve_base --model-tag d24a64r12 --step 8352 --port 8000

Endpoints:
    GET  /           tiny HTML page for manual testing
    GET  /health     model metadata as JSON
    POST /generate   {"prompt": "...", "max_tokens": 64, ...} -> completion

Note: this serves the *base* model, which was pretrained on documents only.
It continues text rather than following chat instructions; prompts that look
like the start of a document (a question, a list, a paragraph) work best.
"""
import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List

from nanochat.checkpoint_manager import find_last_step, load_model
from nanochat.common import autodetect_device_type, compute_init, get_base_dir
from nanochat.engine import Engine

# Filled in by main(); the HTTP handler has no other way to reach them.
MODEL = None
TOKENIZER = None
ENGINE = None
META: Dict = {}
GENERATE_LOCK = threading.Lock()

INDEX_HTML = """<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>nanochat base model</title>
<style>
  body { font-family: -apple-system, "PingFang SC", sans-serif; max-width: 860px; margin: 40px auto; padding: 0 16px; color: #222; }
  h1 { font-size: 20px; }
  textarea { width: 100%; height: 110px; font-size: 15px; padding: 10px; box-sizing: border-box; }
  .row { display: flex; gap: 16px; align-items: center; margin: 12px 0; flex-wrap: wrap; font-size: 14px; }
  input[type=number] { width: 80px; padding: 4px; }
  button { padding: 8px 20px; font-size: 15px; cursor: pointer; }
  pre { background: #f6f8fa; padding: 14px; white-space: pre-wrap; word-break: break-word; min-height: 60px; border-radius: 6px; }
  .meta { color: #666; font-size: 13px; }
</style>
</head>
<body>
<h1>nanochat base model playground</h1>
<p class="meta" id="meta">loading model info...</p>
<textarea id="prompt" placeholder="输入一个文本开头，模型会继续往下写，例如：The capital of France is">The capital of France is</textarea>
<div class="row">
  <label>max_tokens <input id="max_tokens" type="number" value="64"></label>
  <label>temperature <input id="temperature" type="number" value="0.6" step="0.1"></label>
  <label>top_k <input id="top_k" type="number" value="50"></label>
  <label>seed <input id="seed" type="number" value="42"></label>
  <button id="run">生成</button>
</div>
<div class="meta" id="stats"></div>
<pre id="out"></pre>
<script>
async function loadHealth() {
  const r = await fetch('/health');
  const j = await r.json();
  document.getElementById('meta').textContent =
    'model_tag=' + j.model_tag + ' step=' + j.step + ' params=' + j.params +
    ' device=' + j.device + ' | 这是 base 模型，做文本续写，不是对话模型';
}
async function generate() {
  const body = {
    prompt: document.getElementById('prompt').value,
    max_tokens: parseInt(document.getElementById('max_tokens').value, 10),
    temperature: parseFloat(document.getElementById('temperature').value),
    top_k: parseInt(document.getElementById('top_k').value, 10),
    seed: parseInt(document.getElementById('seed').value, 10)
  };
  document.getElementById('out').textContent = '生成中...';
  const t0 = performance.now();
  const r = await fetch('/generate', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  const j = await r.json();
  document.getElementById('out').textContent = j.output || JSON.stringify(j, null, 2);
  document.getElementById('stats').textContent =
    (performance.now() - t0).toFixed(0) + ' ms | ' + j.completion_tokens + ' tokens | ' +
    j.tokens_per_second + ' tok/s';
}
document.getElementById('run').addEventListener('click', generate);
loadHealth();
</script>
</body>
</html>
"""


def build_prompt_ids(prompt: str) -> List[int]:
    # Pretraining prepends BOS to every document, so the model expects one.
    # Without it the activations are off-distribution and sampling degenerates
    # into token repetition.
    return [TOKENIZER.get_bos_token_id()] + TOKENIZER.encode(prompt)


def run_generation(prompt: str, max_tokens: int, temperature: float, top_k: int, seed: int) -> Dict:
    bos = TOKENIZER.get_bos_token_id()
    assistant_end = TOKENIZER.encode_special("<|assistant_end|>")
    prompt_ids = build_prompt_ids(prompt)

    started = time.time()
    completion: List[int] = []
    for token_column, _token_masks in ENGINE.generate(
        prompt_ids,
        num_samples=1,
        max_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        seed=seed,
    ):
        token = token_column[0]
        # The base model was never trained on chat turns, so treat the chat
        # end markers purely as stop signals instead of expecting them.
        if token in (bos, assistant_end):
            break
        completion.append(token)
    elapsed = time.time() - started

    text = TOKENIZER.decode(completion) if completion else ""
    return {
        "prompt": prompt,
        "output": text,
        "completion_tokens": len(completion),
        "seconds": round(elapsed, 3),
        "tokens_per_second": round(len(completion) / elapsed, 1) if elapsed > 0 else 0.0,
        "settings": {"max_tokens": max_tokens, "temperature": temperature, "top_k": top_k, "seed": seed},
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
            self.send_json(200, META)
        else:
            self.send_json(404, {"error": "not found", "paths": ["/", "/health", "POST /generate"]})

    def do_POST(self):
        if self.path != "/generate":
            self.send_json(404, {"error": "not found", "paths": ["/", "/health", "POST /generate"]})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            prompt = str(payload.get("prompt", ""))
            max_tokens = int(payload.get("max_tokens", 64))
            temperature = float(payload.get("temperature", 0.6))
            top_k = int(payload.get("top_k", 50))
            seed = int(payload.get("seed", 42))
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.send_json(400, {"error": f"bad request: {exc}"})
            return

        max_tokens = max(1, min(max_tokens, 512))
        with GENERATE_LOCK:
            try:
                result = run_generation(prompt, max_tokens, temperature, top_k, seed)
            except Exception as exc:  # keep the server alive, surface the error to the caller
                self.send_json(500, {"error": f"generation failed: {exc}"})
                return
        self.send_json(200, result)


def main():
    global MODEL, TOKENIZER, ENGINE, META

    parser = argparse.ArgumentParser(description="Serve a nanochat base checkpoint over HTTP")
    parser.add_argument("--source", type=str, default="base", choices=["base"], help="Only base checkpoints are served")
    parser.add_argument("--model-tag", type=str, default="d24a64r12", help="Model tag under base_checkpoints")
    parser.add_argument("--step", type=int, default=None, help="Checkpoint step; default is the last one")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    device_type = autodetect_device_type()
    _ddp, _rank, _local_rank, _world_size, device = compute_init(device_type)
    MODEL, TOKENIZER, _meta = load_model(args.source, device, phase="eval", model_tag=args.model_tag, step=args.step)
    ENGINE = Engine(MODEL, TOKENIZER)

    config = MODEL.config
    resolved_step = args.step
    if resolved_step is None:
        resolved_step = find_last_step(os.path.join(get_base_dir(), "base_checkpoints", args.model_tag))
    META = {
        "model_tag": args.model_tag,
        "step": resolved_step,
        "device": str(device),
        "params": sum(p.numel() for p in MODEL.parameters()),
        "config": {
            "sequence_len": config.sequence_len,
            "vocab_size": config.vocab_size,
            "n_layer": config.n_layer,
            "n_head": config.n_head,
            "n_kv_head": config.n_kv_head,
            "n_embd": config.n_embd,
        },
        "note": "base model: text continuation, not an instruction-tuned chat model",
    }
    print(f"[serve] listening on http://{args.host}:{args.port}", flush=True)
    print(f"[serve] {json.dumps(META, ensure_ascii=False)}", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()

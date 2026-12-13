"""Generator backends. All decoding is greedy (temperature 0) so that, for a fixed
harness, the only randomness left is the question sample; that makes the bootstrap
over questions the natural noise baseline.

Every backend exposes ``generate(list_of_messages, max_new_tokens) -> list[str]`` and
is wrapped by ``CachedGenerator`` which memoises outputs in SQLite keyed by the exact
prompt, so harnesses that happen to build identical prompts are generated once.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

Messages = list[dict]


class Generator:
    name: str

    def generate(self, batch: list[Messages], max_new_tokens: int) -> list[str]:
        raise NotImplementedError

    def close(self):
        pass


# --------------------------------------------------------------------------- mock

class MockGenerator(Generator):
    """Deterministic stand-in used by tests and dry runs. ``skill`` biases which
    capitalised span it picks, so different mock "models" disagree in a way that
    depends on the retrieved context, which is enough to exercise the analysis."""

    def __init__(self, name: str = "mock", skill: int = 0):
        self.name = name
        self.skill = skill

    def generate(self, batch, max_new_tokens):
        outs = []
        for msgs in batch:
            text = msgs[-1]["content"]
            q = text.rsplit("Question:", 1)[-1]
            ctx = text.split("Question:", 1)[0]
            qwords = set(re.findall(r"\w+", q.lower()))
            spans = [s for s in re.findall(r"(?:[A-Z][\w'-]+ ?){1,3}", ctx)
                     if not set(s.lower().split()) & qwords and len(s) > 3]
            common = [s.strip() for s, _ in Counter(spans).most_common(3)] or ["unknown"]
            ans = common[min(self.skill, len(common) - 1)]
            if "Search:" in text and "Answer:" not in text[-50:] and self.skill % 2:
                outs.append(f"Search: {ans}")
            elif "step by step" in text:
                outs.append(f"The documents mention {ans}.\nAnswer: {ans}")
            else:
                outs.append(ans)
        return outs


# --------------------------------------------------------------------------- HF local

class HFGenerator(Generator):
    def __init__(self, model_id: str, name: str | None = None, dtype: str = "bfloat16",
                 max_batch_tokens: int = 24000, max_batch: int = 16):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.name = name or model_id.split("/")[-1]
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=getattr(torch, dtype), device_map="cuda")
        self.model.eval()
        self.max_batch_tokens = max_batch_tokens
        self.max_batch = max_batch

    def _render(self, msgs: Messages) -> str:
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)

    def generate(self, batch, max_new_tokens):
        texts = [self._render(m) for m in batch]
        lens = [len(self.tok(t, add_special_tokens=False).input_ids) for t in texts]
        order = sorted(range(len(texts)), key=lambda i: -lens[i])
        outs: list[str | None] = [None] * len(texts)
        i = 0
        while i < len(order):
            # grow the batch while the padded token count stays under budget
            j = i + 1
            while (j < len(order) and j - i < self.max_batch
                   and (j - i + 1) * (lens[order[i]] + max_new_tokens) <= self.max_batch_tokens):
                j += 1
            idx = order[i:j]
            try:
                res = self._run([texts[k] for k in idx], max_new_tokens)
            except self.torch.cuda.OutOfMemoryError:
                self.torch.cuda.empty_cache()
                if len(idx) == 1:
                    raise
                self.max_batch_tokens = max(2000, self.max_batch_tokens // 2)
                continue
            for k, r in zip(idx, res):
                outs[k] = r
            i = j
        return outs

    def _run(self, texts, max_new_tokens):
        torch = self.torch
        enc = self.tok(texts, return_tensors="pt", padding=True,
                       add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      temperature=None, top_p=None, top_k=None,
                                      pad_token_id=self.tok.pad_token_id)
        new = gen[:, enc.input_ids.shape[1]:]
        return [s.strip() for s in self.tok.batch_decode(new, skip_special_tokens=True)]


# --------------------------------------------------------------------------- HTTP APIs

def _post_json(url, headers, body, timeout=120, retries=5):
    import requests

    for attempt in range(retries):
        try:
            r = requests.post(url, headers=headers, json=body, timeout=timeout)
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
            continue
        if r.status_code in (429, 500, 502, 503, 504, 529) and attempt < retries - 1:
            time.sleep(2 ** attempt)
            continue
        if r.status_code >= 400:
            raise HTTPError(r.status_code, r.text[:300])
        return r.json()


class HTTPError(RuntimeError):
    def __init__(self, status: int, detail: str):
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status


class _HTTPGenerator(Generator):
    concurrency = 8

    def generate(self, batch, max_new_tokens):
        with ThreadPoolExecutor(self.concurrency) as ex:
            return list(ex.map(lambda m: self._one(m, max_new_tokens), batch))


class OpenAICompatGenerator(_HTTPGenerator):
    """Any OpenAI-style /chat/completions endpoint: vLLM, Ollama, OpenRouter, OpenAI."""

    def __init__(self, model: str, base_url: str, api_key_env: str | None = None,
                 name: str | None = None, concurrency: int = 8):
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.key = os.environ.get(api_key_env, "") if api_key_env else ""
        self.name = name or model.split("/")[-1]
        self.concurrency = concurrency

    def _one(self, msgs, max_new_tokens):
        h = {"Content-Type": "application/json"}
        if self.key:
            h["Authorization"] = f"Bearer {self.key}"
        body = {"model": self.model, "messages": msgs, "max_tokens": max_new_tokens,
                "temperature": 0}
        try:
            out = _post_json(self.url, h, body)
        except HTTPError as e:
            # A prompt longer than the model's context is a real harness failure
            # (the context budget did not fit), so it is scored as an empty answer.
            if e.status == 400:
                self.errors = getattr(self, "errors", 0) + 1
                return ""
            raise
        return (out["choices"][0]["message"].get("content") or "").strip()


class LlamaCppGenerator(OpenAICompatGenerator):
    """Starts a local ``llama-server`` for one GGUF file and talks to it through the
    OpenAI-compatible endpoint. Continuous batching over ``parallel`` slots gives far
    better throughput on Windows than HF ``generate`` (which is kernel-launch bound)."""

    def __init__(self, gguf: str, name: str | None = None, parallel: int = 8,
                 ctx_per_slot: int = 4096, port: int = 8090,
                 server: str = "tools/llama.cpp/llama-server.exe"):
        import subprocess

        import requests

        root = Path(__file__).resolve().parent.parent
        self.log = open(root / "cache" / f"llama-server-{port}.log", "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [str(root / server), "-m", str(root / gguf), "--port", str(port),
             "-ngl", "999", "-c", str(parallel * ctx_per_slot), "--parallel", str(parallel),
             "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--no-webui", "--jinja",
             "--temp", "0"],
            stdout=self.log, stderr=subprocess.STDOUT)
        base = f"http://127.0.0.1:{port}"
        for _ in range(300):
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited, see {self.log.name}")
            try:
                if requests.get(base + "/health", timeout=2).status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(1)
        else:
            self.close()
            raise RuntimeError("llama-server did not become healthy")
        super().__init__(model=Path(gguf).stem, base_url=base + "/v1",
                         name=name or Path(gguf).stem, concurrency=parallel)

    def close(self):
        if getattr(self, "proc", None) and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(20)
            except Exception:
                self.proc.kill()
        if getattr(self, "log", None):
            self.log.close()


class VLLMGenerator(OpenAICompatGenerator):
    """Starts a local vLLM OpenAI-compatible server for one HF model (Linux GPU hosts)."""

    def __init__(self, model_id: str, name: str | None = None, port: int = 8100,
                 concurrency: int = 64, max_model_len: int = 8192,
                 gpu_memory_utilization: float = 0.75, dtype: str = "bfloat16",
                 attention_backend: str = "TRITON_ATTN"):
        import subprocess
        import sys

        import requests

        root = Path(__file__).resolve().parent.parent
        (root / "cache").mkdir(exist_ok=True)
        self.log = open(root / "cache" / f"vllm-{port}.log", "w", encoding="utf-8")
        served = name or model_id.split("/")[-1]
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model_id,
             "--served-model-name", served, "--port", str(port), "--dtype", dtype,
             "--max-model-len", str(max_model_len), "--seed", "0",
             "--gpu-memory-utilization", str(gpu_memory_utilization),
             # FlashInfer needs nvcc for JIT kernels, which the GPU host lacks
             "--attention-backend", attention_backend],
            stdout=self.log, stderr=subprocess.STDOUT)
        base = f"http://127.0.0.1:{port}"
        for _ in range(1800):
            if self.proc.poll() is not None:
                raise RuntimeError(f"vLLM server exited, see {self.log.name}")
            try:
                if requests.get(base + "/health", timeout=2).status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(1)
        else:
            self.close()
            raise RuntimeError("vLLM server did not become healthy")
        super().__init__(model=served, base_url=base + "/v1", name=served,
                         concurrency=concurrency)

    def close(self):
        if getattr(self, "proc", None) and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(60)
            except Exception:
                self.proc.kill()
        if getattr(self, "log", None):
            self.log.close()


class AnthropicGenerator(_HTTPGenerator):
    def __init__(self, model: str, name: str | None = None, concurrency: int = 4):
        self.model = model
        self.key = os.environ["ANTHROPIC_API_KEY"]
        self.name = name or model
        self.concurrency = concurrency

    def _one(self, msgs, max_new_tokens):
        system = "\n".join(m["content"] for m in msgs if m["role"] == "system")
        body = {"model": self.model, "max_tokens": max_new_tokens, "temperature": 0,
                "messages": [m for m in msgs if m["role"] != "system"]}
        if system:
            body["system"] = system
        h = {"x-api-key": self.key, "anthropic-version": "2023-06-01",
             "content-type": "application/json"}
        out = _post_json("https://api.anthropic.com/v1/messages", h, body)
        return "".join(b.get("text", "") for b in out["content"]).strip()


class ClovaGenerator(_HTTPGenerator):
    """HyperCLOVA X via CLOVA Studio v3. Key from CLOVA_API_KEY or ``key_file``."""

    def __init__(self, model: str = "HCX-DASH-002", key_file: str | None = None,
                 name: str | None = None, concurrency: int = 2):
        import uuid  # noqa: F401  (used per request)

        key = os.environ.get("CLOVA_API_KEY")
        if not key and key_file:
            key = Path(key_file).read_text(encoding="utf-8").strip()
        if not key:
            raise RuntimeError("CLOVA_API_KEY not set and no key_file given")
        self.key = key
        self.url = f"https://clovastudio.stream.ntruss.com/v3/chat-completions/{model}"
        self.name = name or model
        self.concurrency = concurrency

    def _one(self, msgs, max_new_tokens):
        import uuid

        h = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
             "X-NCP-CLOVASTUDIO-REQUEST-ID": uuid.uuid4().hex}
        body = {"messages": msgs, "maxTokens": max_new_tokens, "temperature": 0.0,
                "topP": 0.8, "repetitionPenalty": 1.0}
        out = _post_json(self.url, h, body)
        return out["result"]["message"]["content"].strip()


# --------------------------------------------------------------------------- cache

class CachedGenerator(Generator):
    def __init__(self, inner: Generator, cache_dir: Path):
        self.inner = inner
        self.name = inner.name
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^\w.-]+", "_", inner.name)
        self.db = sqlite3.connect(cache_dir / f"gen_{slug}.sqlite")
        self.db.execute("CREATE TABLE IF NOT EXISTS gen (k TEXT PRIMARY KEY, v TEXT)")
        self.hits = self.misses = 0

    @staticmethod
    def _key(msgs, max_new_tokens):
        return hashlib.sha1(json.dumps([msgs, max_new_tokens]).encode()).hexdigest()

    def generate(self, batch, max_new_tokens):
        keys = [self._key(m, max_new_tokens) for m in batch]
        found = {}
        for i in range(0, len(keys), 500):
            part = keys[i:i + 500]
            q = f"SELECT k, v FROM gen WHERE k IN ({','.join('?' * len(part))})"
            found.update(self.db.execute(q, part).fetchall())
        todo = sorted({k: i for i, k in enumerate(keys) if k not in found}.items(),
                      key=lambda x: x[1])
        self.hits += len(keys) - len(todo)
        self.misses += len(todo)
        if todo:
            outs = self.inner.generate([batch[i] for _, i in todo], max_new_tokens)
            rows = [(k, o) for (k, _), o in zip(todo, outs)]
            self.db.executemany("INSERT OR REPLACE INTO gen VALUES (?, ?)", rows)
            self.db.commit()
            found.update(rows)
        return [found[k] for k in keys]


def build(spec: dict) -> Generator:
    kind = spec["backend"]
    args = {k: v for k, v in spec.items() if k != "backend"}
    return {"mock": MockGenerator, "hf": HFGenerator, "openai": OpenAICompatGenerator,
            "llamacpp": LlamaCppGenerator, "vllm": VLLMGenerator, "anthropic": AnthropicGenerator,
            "clova": ClovaGenerator}[kind](**args)

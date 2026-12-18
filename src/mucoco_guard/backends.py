"""LLM backends (Live API + deterministic MUCOCO simulator) with SHA-256 disk caching."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import random
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv


@dataclass
class LLMResponse:
    text: str
    token_logprobs: list[float] | None
    top_logprobs: list[list[float]] | None
    has_logprobs: bool
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model_name: str
    mode_stamp: str
    cached: bool = False


class DiskCache:
    """Thread-safe SHA-256 JSONL disk cache for LLM responses."""

    def __init__(self, cache_path: str | Path = "cache/llm_cache.jsonl") -> None:
        self.path = Path(cache_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._store: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        self._store[rec["key"]] = rec["value"]
                    except Exception:
                        continue

    @staticmethod
    def make_key(namespace: str, prompt: str) -> str:
        payload = f"{namespace}\n---\n{prompt}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            return self._store.get(key)

    def put(self, key: str, value: dict[str, Any]) -> None:
        with self._lock:
            if key in self._store:
                return
            self._store[key] = value
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "value": value}) + "\n")


# ---------------------------------------------------------------------------
# Realistic AST Fault Injection Helpers (for Simulated Mode ONLY)
# ---------------------------------------------------------------------------


def _inject_ast_bug(code: str, bug_kind: str, entrypoint: str) -> str:
    """Inject a realistic executable bug into valid Python code for simulated mode."""
    if bug_kind == "syntax_error":
        lines = code.splitlines()
        if len(lines) >= 2:
            lines[-1] = lines[-1].rstrip() + "  # ("
            return lines[0] + "\n" + lines[1].replace(":", "") + "\n" + "\n".join(lines[2:])
        return "def broken(:\n    pass"
    if bug_kind == "invalid_extraction":
        return "I am not sure how to implement this cleanly without more context."
    if bug_kind == "timeout":
        return f"def {entrypoint}(*args, **kwargs):\n    while True:\n        pass"

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code

    mutated = False

    class _BugInjector(ast.NodeTransformer):
        def visit_Compare(self, node: ast.Compare) -> ast.AST:
            nonlocal mutated
            self.generic_visit(node)
            if not mutated and len(node.ops) == 1:
                op = node.ops[0]
                if bug_kind == "boundary_cmp":
                    swap = {
                        ast.Gt: ast.GtE(),
                        ast.GtE: ast.Gt(),
                        ast.Lt: ast.LtE(),
                        ast.LtE: ast.Lt(),
                    }
                    if type(op) in swap:
                        node.ops[0] = swap[type(op)]
                        mutated = True
                elif bug_kind == "eq_flip" and isinstance(op, ast.Eq):
                    node.ops[0] = ast.NotEq()
                    mutated = True
            return node

        def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
            nonlocal mutated
            self.generic_visit(node)
            if not mutated and bug_kind == "demorgan_flip":
                node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
                mutated = True
            return node

        def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
            nonlocal mutated
            self.generic_visit(node)
            if not mutated and bug_kind == "off_by_one_arith":
                if isinstance(node.op, ast.Add) and isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
                    node.right = ast.Constant(value=node.right.value + 1)
                    mutated = True
                elif isinstance(node.op, ast.Sub) and isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
                    node.right = ast.Constant(value=node.right.value + 1)
                    mutated = True
            return node

        def visit_If(self, node: ast.If) -> ast.AST:
            nonlocal mutated
            self.generic_visit(node)
            if not mutated and bug_kind == "branch_polarity" and node.orelse:
                # Forgot to negate condition when swapping branches
                node.body, node.orelse = node.orelse, node.body
                mutated = True
            return node

    new_tree = _BugInjector().visit(copy.deepcopy(tree))
    ast.fix_missing_locations(new_tree)
    out = ast.unparse(new_tree)
    if not mutated:
        # Guaranteed fallback subtle bug: return wrong constant on non-empty or empty input
        fn = next((n for n in new_tree.body if isinstance(n, ast.FunctionDef)), None)
        if fn and fn.body:
            # Flip first Constant integer if any, else append wrong return for empty check
            for n in ast.walk(new_tree):
                if isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool):
                    n.value = n.value + 1
                    mutated = True
                    break
            out = ast.unparse(new_tree)
    return out


class SimulatedLLMBackend:
    """Deterministic simulation backend modeling empirical MUCOCO inconsistency profiles."""

    def __init__(self, seed: int = 42, cache_dir: str | Path = "cache") -> None:
        self.seed = seed
        self.model_name = "simulated-mucoco-v1"
        self.mode_stamp = "SIMULATED_BENCHMARK"
        self.cache = DiskCache(Path(cache_dir) / "sim_cache.jsonl")

    def _sim_logprobs(self, text: str, rng: random.Random, is_buggy: bool, overconfident: bool) -> tuple[list[float], list[list[float]]]:
        n_toks = max(12, min(80, len(text.split()) + 8))
        token_lps: list[float] = []
        top_lps: list[list[float]] = []
        for _ in range(n_toks):
            if not is_buggy or overconfident:
                # High confidence ~0.88 - 0.98
                p = rng.uniform(0.86, 0.985)
            else:
                # Uncertain ~0.52 - 0.85
                p = rng.uniform(0.48, 0.86)
            lp = float(max(-10.0, min(-1e-4, __import__("math").log(p))))
            rem = max(1e-5, 1.0 - p)
            alt1 = __import__("math").log(rem * 0.65)
            alt2 = __import__("math").log(rem * 0.35)
            token_lps.append(round(lp, 5))
            top_lps.append([round(lp, 5), round(alt1, 5), round(alt2, 5)])
        return token_lps, top_lps

    def generate(
        self,
        prompt: str,
        task_id: str,
        variant: str,
        entrypoint: str,
        operator: str = "",
        family: str = "",
        seed: int = 42,
        context: dict[str, Any] | None = None,
    ) -> LLMResponse:
        ctx = context or {}
        task = ctx.get("task", {})
        ref_code = ctx.get("ref_code") or task.get("reference_code") or f"def {entrypoint}(*args):\n    return None"

        # Deterministic RNG keyed by task + variant + operator + seed
        key_str = f"{self.seed}:{seed}:{task_id}:{variant}:{operator}"
        h = int(hashlib.sha256(key_str.encode()).hexdigest()[:12], 16)
        rng = random.Random(h)

        # Determine realistic MUCOCO behavior
        is_buggy = False
        overconfident = False
        code_out = ref_code

        if variant == "orig":
            # ~5% baseline task error rate (produces CONSISTENT_INCORRECT if mut has same bug, or INCONSISTENT if mut differs)
            p_orig_err = 0.06
            if rng.random() < p_orig_err:
                is_buggy = True
                overconfident = rng.random() < 0.45
                bug = rng.choice(["boundary_cmp", "off_by_one_arith"])
                code_out = _inject_ast_bug(ref_code, bug, entrypoint)
            text = f"```python\n{code_out}\n```"

        elif variant == "mut":
            # Empirical MUCOCO CER profile: ~13% lexical, ~18% syntactic, ~17% logical
            fam_rate = {"lexical": 0.13, "syntactic": 0.19, "logical": 0.17}.get(family, 0.16)
            orig_had_bug = bool(ctx.get("orig_had_bug", False))
            if orig_had_bug:
                # 55% chance mutated shares same bug (CONSISTENT_INCORRECT), 45% differs (INCONSISTENT_INCORRECTNESS or CORRECTNESS)
                if rng.random() < 0.55:
                    is_buggy = True
                    code_out = _inject_ast_bug(ref_code, "boundary_cmp", entrypoint)
                else:
                    code_out = ref_code  # passes on mut while orig failed!
            elif rng.random() < fam_rate:
                is_buggy = True
                overconfident = rng.random() < 0.35
                # Mix of correctness, incorrectness, and invalidity bugs
                r_type = rng.random()
                if r_type < 0.16:
                    bug = rng.choice(["syntax_error", "invalid_extraction", "timeout"])
                elif family == "syntactic":
                    bug = rng.choice(["branch_polarity", "off_by_one_arith", "boundary_cmp"])
                elif family == "logical":
                    bug = rng.choice(["demorgan_flip", "boundary_cmp", "off_by_one_arith"])
                else:
                    bug = rng.choice(["boundary_cmp", "eq_flip", "off_by_one_arith"])
                code_out = _inject_ast_bug(ref_code, bug, entrypoint)
            text = code_out if "I am not sure" in code_out else f"```python\n{code_out}\n```"

        elif variant == "repair":
            # Single-model repair succeeds ~82% of the time when given concrete fuzz witness
            fuzz_res = ctx.get("fuzz_res")
            has_witness = fuzz_res is not None and getattr(fuzz_res, "witness", None) is not None
            p_fix = 0.84 if has_witness else 0.70
            if rng.random() < p_fix:
                code_out = task.get("reference_code", ref_code)
                is_buggy = False
            else:
                is_buggy = True
                code_out = _inject_ast_bug(task.get("reference_code", ref_code), "off_by_one_arith", entrypoint)
            text = f"```python\n{code_out}\n```"
        else:
            text = f"```python\n{ref_code}\n```"

        tok_lps, top_lps = self._sim_logprobs(text, rng, is_buggy=is_buggy, overconfident=overconfident)
        p_toks = max(45, len(prompt.split()) * 2)
        c_toks = max(25, len(text.split()) * 2)
        return LLMResponse(
            text=text,
            token_logprobs=tok_lps,
            top_logprobs=top_lps,
            has_logprobs=True,
            prompt_tokens=p_toks,
            completion_tokens=c_toks,
            total_tokens=p_toks + c_toks,
            model_name=self.model_name,
            mode_stamp=self.mode_stamp,
            cached=False,
        )


class LiveLLMBackend:
    """Live API backend supporting Gemini (google-genai), OpenAI, DeepSeek, and OpenRouter."""

    def __init__(
        self,
        provider: str,
        model: str,
        api_key: str,
        cache_dir: str | Path = "cache",
        max_retries: int = 4,
    ) -> None:
        self.provider = provider.lower()
        self.model_name = model
        self.api_key = api_key
        self.mode_stamp = f"LIVE_LLM ({self.model_name})"
        self.cache = DiskCache(Path(cache_dir) / "llm_cache.jsonl")
        self.max_retries = max_retries
        self._logprobs_supported: bool | None = True
        self._rate_lock = threading.Lock()
        self._last_call_ts = 0.0

        if self.provider == "gemini":
            from google import genai
            self._gemini_client = genai.Client(api_key=self.api_key)
        else:
            self._gemini_client = None

    def _call_gemini(self, prompt: str) -> dict[str, Any]:
        from google.genai import types

        use_lp = bool(self._logprobs_supported)
        cfg_kwargs: dict[str, Any] = {"temperature": 0.0}
        if use_lp:
            cfg_kwargs["response_logprobs"] = True
            cfg_kwargs["logprobs"] = 3

        try:
            resp = self._gemini_client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
        except Exception as exc:
            msg = str(exc)
            if use_lp and ("logprobs" in msg.lower() or "400" in msg):
                self._logprobs_supported = False
                resp = self._gemini_client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.0),
                )
            else:
                raise

        text = resp.text or ""
        usage = getattr(resp, "usage_metadata", None)
        p_toks = int(getattr(usage, "prompt_token_count", 0) or max(1, len(prompt) // 4))
        c_toks = int(getattr(usage, "candidates_token_count", 0) or max(1, len(text) // 4))
        t_toks = int(getattr(usage, "total_token_count", 0) or (p_toks + c_toks))

        token_lps: list[float] | None = None
        top_lps: list[list[float]] | None = None
        cand = resp.candidates[0] if getattr(resp, "candidates", None) else None
        lp_res = getattr(cand, "logprobs_result", None) if cand else None
        if lp_res and getattr(lp_res, "chosen_candidates", None):
            token_lps = [float(c.log_probability) for c in lp_res.chosen_candidates if c.log_probability is not None]
            if getattr(lp_res, "top_candidates", None):
                top_lps = [
                    [float(tc.log_probability) for tc in top.candidates if tc.log_probability is not None]
                    for top in lp_res.top_candidates
                ]
        elif cand and getattr(cand, "avg_logprobs", None) is not None:
            token_lps = [float(cand.avg_logprobs)]

        return {
            "text": text,
            "token_logprobs": token_lps,
            "top_logprobs": top_lps,
            "has_logprobs": bool(token_lps),
            "prompt_tokens": p_toks,
            "completion_tokens": c_toks,
            "total_tokens": t_toks,
        }

    def _call_openai_compat(self, prompt: str) -> dict[str, Any]:
        base_urls = {
            "openai": "https://api.openai.com/v1/chat/completions",
            "deepseek": "https://api.deepseek.com/v1/chat/completions",
            "openrouter": "https://openrouter.ai/api/v1/chat/completions",
        }
        url = base_urls[self.provider]
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        }
        if self._logprobs_supported:
            body["logprobs"] = True
            body["top_logprobs"] = 5

        with httpx.Client(timeout=60.0) as client:
            r = client.post(url, headers=headers, json=body)
            if r.status_code == 400 and body.get("logprobs"):
                self._logprobs_supported = False
                body.pop("logprobs", None)
                body.pop("top_logprobs", None)
                r = client.post(url, headers=headers, json=body)
            r.raise_for_status()
            data = r.json()

        choice = data["choices"][0]
        text = choice["message"]["content"] or ""
        usage = data.get("usage", {})
        p_toks = int(usage.get("prompt_tokens", max(1, len(prompt) // 4)))
        c_toks = int(usage.get("completion_tokens", max(1, len(text) // 4)))
        t_toks = int(usage.get("total_tokens", p_toks + c_toks))

        token_lps: list[float] | None = None
        top_lps: list[list[float]] | None = None
        lp_info = choice.get("logprobs")
        if lp_info and isinstance(lp_info, dict) and lp_info.get("content"):
            token_lps = []
            top_lps = []
            for tok in lp_info["content"]:
                if tok.get("logprob") is not None:
                    token_lps.append(float(tok["logprob"]))
                    tops = [float(t["logprob"]) for t in tok.get("top_logprobs", []) if t.get("logprob") is not None]
                    top_lps.append(tops)

        return {
            "text": text,
            "token_logprobs": token_lps,
            "top_logprobs": top_lps,
            "has_logprobs": bool(token_lps),
            "prompt_tokens": p_toks,
            "completion_tokens": c_toks,
            "total_tokens": t_toks,
        }

    def generate(
        self,
        prompt: str,
        task_id: str,
        variant: str,
        entrypoint: str,
        operator: str = "",
        family: str = "",
        seed: int = 42,
        context: dict[str, Any] | None = None,
    ) -> LLMResponse:
        cache_key = DiskCache.make_key(f"{self.provider}:{self.model_name}", prompt)
        cached = self.cache.get(cache_key)
        if cached is not None:
            return LLMResponse(
                text=cached["text"],
                token_logprobs=cached.get("token_logprobs"),
                top_logprobs=cached.get("top_logprobs"),
                has_logprobs=bool(cached.get("has_logprobs", False)),
                prompt_tokens=int(cached.get("prompt_tokens", 0)),
                completion_tokens=int(cached.get("completion_tokens", 0)),
                total_tokens=int(cached.get("total_tokens", 0)),
                model_name=self.model_name,
                mode_stamp=self.mode_stamp,
                cached=True,
            )

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                if self.provider == "gemini":
                    res = self._call_gemini(prompt)
                else:
                    res = self._call_openai_compat(prompt)
                self.cache.put(cache_key, res)
                return LLMResponse(
                    text=res["text"],
                    token_logprobs=res.get("token_logprobs"),
                    top_logprobs=res.get("top_logprobs"),
                    has_logprobs=bool(res.get("has_logprobs", False)),
                    prompt_tokens=int(res["prompt_tokens"]),
                    completion_tokens=int(res["completion_tokens"]),
                    total_tokens=int(res["total_tokens"]),
                    model_name=self.model_name,
                    mode_stamp=self.mode_stamp,
                    cached=False,
                )
            except Exception as exc:
                last_err = exc
                msg = str(exc)
                m_delay = re.search(r"retry(?:Delay['\":\s]+| in )(\d+(?:\.\d+)?)\s*s", msg, re.IGNORECASE)
                if m_delay:
                    wait_s = min(75.0, float(m_delay.group(1)) + random.uniform(1.0, 2.5))
                else:
                    wait_s = min(30.0, (2 ** attempt) + random.uniform(0.3, 1.2))
                time.sleep(wait_s)

        raise RuntimeError(f"Live LLM call failed after {self.max_retries} attempts: {last_err}")


def detect_live_provider() -> tuple[str, str, str] | None:
    """Detect available API key in .env / environment."""
    load_dotenv()
    candidates = [
        ("openai", "OPENAI_API_KEY", "gpt-4o-mini"),
        ("deepseek", "DEEPSEEK_API_KEY", "deepseek-chat"),
        ("openrouter", "OPENROUTER_API_KEY", "openai/gpt-4o-mini"),
        ("gemini", "GEMINI_API_KEY", "gemini-3.5-flash-lite"),
    ]
    for provider, env_var, default_model in candidates:
        key = os.environ.get(env_var, "").strip()
        if key:
            return provider, key, default_model
    return None


def create_backend(
    mode: str = "auto",
    provider: str | None = None,
    model: str | None = None,
    cache_dir: str | Path = "cache",
    seed: int = 42,
) -> SimulatedLLMBackend | LiveLLMBackend:
    """Create either a LiveLLMBackend or SimulatedLLMBackend."""
    load_dotenv()
    if mode == "simulated":
        return SimulatedLLMBackend(seed=seed, cache_dir=cache_dir)

    if provider:
        env_map = {
            "openai": ("OPENAI_API_KEY", "gpt-4o-mini"),
            "deepseek": ("DEEPSEEK_API_KEY", "deepseek-chat"),
            "openrouter": ("OPENROUTER_API_KEY", "openai/gpt-4o-mini"),
            "gemini": ("GEMINI_API_KEY", "gemini-3.5-flash-lite"),
        }
        if provider not in env_map:
            raise ValueError(f"Unsupported provider: {provider}")
        env_var, default_model = env_map[provider]
        key = os.environ.get(env_var, "").strip()
        if not key:
            if mode == "live":
                raise RuntimeError(f"Missing {env_var} for --mode live")
            return SimulatedLLMBackend(seed=seed, cache_dir=cache_dir)
        return LiveLLMBackend(provider=provider, model=model or default_model, api_key=key, cache_dir=cache_dir)

    detected = detect_live_provider()
    if detected is None:
        if mode == "live":
            raise RuntimeError("No API key found in .env or environment for --mode live")
        return SimulatedLLMBackend(seed=seed, cache_dir=cache_dir)

    det_provider, det_key, det_model = detected
    return LiveLLMBackend(
        provider=det_provider,
        model=model or det_model,
        api_key=det_key,
        cache_dir=cache_dir,
    )

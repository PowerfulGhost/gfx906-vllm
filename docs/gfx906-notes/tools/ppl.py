#!/usr/bin/env python3
"""ppl.py -- perplexity on the fixed 8 KB text (correctness gate 3).

Gate: within +-3% of llama.cpp's reported value (PPL b1 ~= 4.22-4.25 per the
llama.cpp fork's records; the fork's own Q8_0 numbers are in
notes/02_measured_baseline.md).

Path A (preferred): OpenAI `/v1/completions` with `echo=true`, `logprobs=N`,
`max_tokens=0` -- vLLM returns `prompt_logprobs` for every prompt token, so
PPL = exp(-mean(logprob)) needs no engine internals.

Path B: in-process `vllm.LLM` with `prompt_logprobs` (importable engine tree).

If neither is available the run is written with status PENDING and the reason
-- never a guessed number.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
from pathlib import Path

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
sys.path.insert(0, str(BENCH))
import common as C  # noqa: E402


def tokenize_with_llama(text: str) -> list[int]:
    """Exact token ids via llama-tokenize (vocab-only, runs in the ROCm image)."""
    import subprocess
    import tempfile
    binp = C.LLAMA_TOKENIZE
    model = C.MODELS_Q8 / "Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf"
    if not binp.exists():
        return []
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(text)
        tmp = f.name
    try:
        env = {"LD_LIBRARY_PATH": f"{binp.parent}:/opt/rocm/lib:/opt/rocm/lib/llvm/lib"}
        p = subprocess.run([str(binp), "-m", str(model), "-f", tmp, "--ids"],
                           capture_output=True, timeout=600, env={**{},
                                                                   "LD_LIBRARY_PATH": env["LD_LIBRARY_PATH"]})
        out = (p.stdout + p.stderr).decode("utf-8", errors="replace")
        import re
        m = re.search(r"\[([\d,\s]*)\]", out)
        return [int(x) for x in re.findall(r"\d+", m.group(1))] if m else []
    finally:
        Path(tmp).unlink(missing_ok=True)


def ppl_from_logprobs(logprobs: list[float]) -> float:
    vals = [x for x in logprobs if x is not None and math.isfinite(x)]
    if not vals:
        raise SystemExit("no finite logprobs returned")
    return math.exp(-sum(vals) / len(vals))


def api_prompt_logprobs(base_url: str, model: str, ids: list[int],
                        timeout: float = 1800) -> list[float] | None:
    payload = {
        "model": model,
        "prompt": ids,
        "max_tokens": 0,
        "temperature": 0.0,
        "echo": True,
        "logprobs": 1,
    }
    req = urllib.request.Request(base_url.rstrip("/") + "/v1/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    ch = (d.get("choices") or [{}])[0]
    plp = ch.get("prompt_logprobs")
    if not plp:
        return None
    out = []
    for item in plp:
        if item is None:
            out.append(None)
        elif isinstance(item, dict):
            # vLLM: {token_id: {"logprob": x, ...}} or {"logprob": x}
            if "logprob" in item:
                out.append(item["logprob"])
            else:
                # first entry = chosen token
                v = next(iter(item.values()))
                out.append(v.get("logprob") if isinstance(v, dict) else v)
        else:
            out.append(float(item))
    return out


def engine_prompt_logprobs(model: str, ids: list[int], tp: int, pp: int,
                           max_model_len: int) -> list[float] | None:
    try:
        from vllm import LLM, SamplingParams  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        print(f"[ppl] vllm import failed: {exc}")
        return None
    llm = LLM(model=model, tensor_parallel_size=tp, pipeline_parallel_size=pp,
              max_model_len=max_model_len, enforce_eager=True)
    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
    outs = llm.generate(prompt_token_ids=[ids], sampling_params=sp)
    plp = outs[0].prompt_logprobs
    if not plp:
        return None
    out = []
    for i, item in enumerate(plp):
        if i == 0 or item is None:
            out.append(None)
        else:
            v = item.get(ids[i]) if isinstance(item, dict) else None
            out.append(v.logprob if v is not None else None)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="perplexity on the fixed 8 KB text")
    ap.add_argument("--model", default=None)
    ap.add_argument("--model-name", default=None)
    ap.add_argument("--data", default=str(BENCH / "prompts" / "corpus" / "ppl_8kb.txt"))
    ap.add_argument("--engine", default="auto", choices=["auto", "vllm-engine", "openai"])
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--max-seq-len", type=int, default=8192)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--pp", type=int, default=1)
    ap.add_argument("--tag", default="ppl")
    ap.add_argument("--gpus", default=None)
    args = ap.parse_args(argv)

    text = Path(args.data).read_text()
    run = C.Run("l0", args.tag, f"data={args.data} engine={args.engine}",
                cmd=" ".join(sys.argv), gpus=args.gpus)
    with run.stdout():
        import hashlib
        run.set("data_sha256", hashlib.sha256(text.encode()).hexdigest())
        run.set("data_bytes", len(text))
        ids = tokenize_with_llama(text)
        run.set("n_tokens", len(ids))
        lps = None
        used = None
        why = []
        if args.engine in ("auto", "openai"):
            try:
                lps = api_prompt_logprobs(args.base_url, args.model_name or args.model or "", ids)
                used = "openai-prompt-logprobs" if lps else None
                if not lps:
                    why.append("OpenAI endpoint returned no prompt_logprobs")
            except Exception as exc:  # noqa: BLE001
                why.append(f"OpenAI request failed: {type(exc).__name__}: {exc}")
        if lps is None and args.engine in ("auto", "vllm-engine") and args.model:
            try:
                lps = engine_prompt_logprobs(args.model, ids, args.tp, args.pp,
                                             args.max_seq_len)
                used = "vllm-engine" if lps else None
                if not lps:
                    why.append("in-process LLM returned no prompt_logprobs")
            except Exception as exc:  # noqa: BLE001
                why.append(f"engine path failed: {type(exc).__name__}: {exc}")
        if lps is None:
            run.set("status", "PENDING")
            run.set("reason", "; ".join(why) or "no logprob source available")
            print("[ppl] PENDING: " + "; ".join(why or ["no logprob source available"]))
            (run.dir / "ppl.json").write_text(json.dumps(
                {"status": "PENDING", "reason": why}, indent=1) + "\n")
            run.finish(status="PENDING")
            return 0
        vals = [x for x in lps[1:] if x is not None and math.isfinite(x)]
        ppl = ppl_from_logprobs(lps[1:])
        run.set("source", used)
        run.set("n_scored", len(vals))
        run.set("mean_nll", -sum(vals) / len(vals))
        run.set("ppl", ppl)
        # reference band from notes/06_bench_protocol.md gate 3 (llama.cpp b1 4.22-4.25)
        run.set("reference_band", "4.22-4.25 (llama.cpp Q8_0 b1); gate +-3%")
        run.set("gate", "pass" if 4.22 * 0.97 <= ppl <= 4.25 * 1.03 else "fail")
        (run.dir / "ppl.json").write_text(json.dumps(
            {"ppl": ppl, "n_scored": len(vals), "source": used}, indent=1) + "\n")
        print(f"[ppl] PPL = {ppl:.4f} over {len(vals)} tokens ({used}); "
              f"gate={'PASS' if 4.22*0.97 <= ppl <= 4.25*1.03 else 'FAIL'}")
    run.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())

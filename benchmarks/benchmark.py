"""Measure real vLLM SSE latency, aggregate throughput, and long-context needle retrieval."""
import argparse
import asyncio
import json
import math
import os
import secrets
import statistics
import time
from pathlib import Path

import aiohttp
import sentencepiece as spm


def pct(values, p):
    return round(sorted(values)[min(len(values) - 1, math.ceil(p * len(values)) - 1)], 3) if values else None


class Corpus:
    def __init__(self, model):
        self.sp = spm.SentencePieceProcessor(model_file=str(model / "tokenizer.model"))
        self.code = [self.sp.piece_to_id(f"<ctrl{i}>") for i in (0, 1, 2, 100)]
        blocks = [
            "The field team measured the river every morning and compared the readings with the previous season. ",
            "To compute a weighted mean, divide the sum of weighted observations by the sum of their weights. ",
            "The service writes an event only after the transaction commits. Duplicate event identifiers are ignored. ",
            "A ceramic sample was cooled gradually and inspected under a microscope. The operator recorded the grain size. ",
            "def clamp(value, lower, upper): return max(lower, min(value, upper))\n",
            "The archivist catalogued correspondence, maps, notebooks and photographs in separate collections. ",
        ]
        self.filler = self.sp.encode("".join(blocks))

    def prompt(self, n, tag):
        sp = self.sp
        start, thought, answer, end = self.code
        # A fresh identifier before the first full cache block makes these independent cold prompts.
        code = "".join(str(secrets.randbelow(10)) for _ in range(6))
        header = (
            sp.encode("System")
            + [start]
            + sp.encode("Request " + tag + ". Answer the final question with the six digits only.")
            + [end]
            + sp.encode("\nUser")
            + [start]
        )
        needle = sp.encode(" The unique six digit verification code is " + code + ". ")
        trailer = sp.encode("\nWhat is the six digit verification code?") + [end] + sp.encode("\nAssistant") + [start, thought, answer]
        room = n - len(header) - len(needle) - len(trailer)
        if room < 0:
            raise ValueError(f"{n} tokens is too short for the prompt")

        def fill(count):
            return (self.filler * ((count + len(self.filler) - 1) // len(self.filler)))[:count]

        before = room // 16
        ids = header + fill(before) + needle + fill(room - before) + trailer
        assert len(ids) == n
        return ids, code


async def run(args):
    corpus = Corpus(Path(args.model))
    url = args.url.rstrip("/") + "/v1/completions"
    headers = {}
    api_key = args.api_key or os.environ.get("VLLM_API_KEY", "")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    barrier = asyncio.Event()
    ready = asyncio.Queue()
    conn = aiohttp.TCPConnector(limit=0)
    timeout = aiohttp.ClientTimeout(total=args.timeout, sock_read=args.timeout)
    async with aiohttp.ClientSession(connector=conn, timeout=timeout, headers=headers) as client:
        async def one(idx):
            ids, needle = corpus.prompt(args.input, secrets.token_hex(12))
            body = {
                "model": args.served_model,
                "prompt": ids,
                "temperature": 0,
                "max_tokens": args.output,
                "ignore_eos": True,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            data = json.dumps(body, separators=(",", ":")).encode()
            await ready.put(True)
            await barrier.wait()
            start = time.perf_counter()
            first = None
            pieces = []
            deltas = []
            last = None
            usage = {}
            finished = False
            try:
                async with client.post(url, data=data, headers={"Content-Type": "application/json"}) as response:
                    response.raise_for_status()
                    async for line in response.content:
                        if not line.startswith(b"data:"):
                            continue
                        raw = line[5:].strip()
                        if raw == b"[DONE]":
                            finished = True
                            break
                        evt = json.loads(raw)
                        if evt.get("error"):
                            raise RuntimeError(str(evt["error"])[:220])
                        if evt.get("usage"):
                            usage = evt["usage"]
                        for choice in evt.get("choices", []):
                            piece = choice.get("text", "")
                            if piece:
                                now = time.perf_counter()
                                if first is None:
                                    first = now
                                if last is not None:
                                    deltas.append(now - last)
                                last = now
                                pieces.append(piece)
            except Exception as e:
                return dict(i=idx, ok=False, error=repr(e)[:350], elapsed_s=round(time.perf_counter() - start, 3))
            elapsed = time.perf_counter() - start
            text = "".join(pieces)
            return dict(
                i=idx,
                ok=finished and usage.get("prompt_tokens") == args.input and usage.get("completion_tokens") == args.output,
                needle_match=needle in text[:40],
                sample=text[:45],
                expected=needle,
                usage=usage,
                ttft_s=round(first - start, 4) if first else None,
                elapsed_s=round(elapsed, 4),
                median_chunk_gap_ms=round(1000 * statistics.median(deltas), 2) if deltas else None,
            )

        tasks = [asyncio.create_task(one(i)) for i in range(args.concurrency)]
        for _ in tasks:
            await ready.get()
        start = time.perf_counter()
        barrier.set()
        rows = await asyncio.gather(*tasks)
        wall = time.perf_counter() - start
    good = [r for r in rows if r["ok"]]
    result = dict(
        tag=args.tag,
        prompt_tokens=args.input,
        requested_output=args.output,
        concurrency=args.concurrency,
        completed=len(good),
        errors=len(rows) - len(good),
        needle_matches=sum(r["needle_match"] for r in good),
        wall_s=round(wall, 3),
        aggregate_output_tps=round(sum(r["usage"]["completion_tokens"] for r in good) / wall, 2),
        ttft_p50_s=pct([r["ttft_s"] for r in good if r["ttft_s"] is not None], 0.5),
        ttft_p95_s=pct([r["ttft_s"] for r in good if r["ttft_s"] is not None], 0.95),
        latency_p95_s=pct([r["elapsed_s"] for r in good], 0.95),
        rows=rows,
    )
    print(json.dumps(result), flush=True)
    return 0 if len(good) == len(rows) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default=os.environ.get("ERGO_MODEL_DIR", "/workspace/ergo/model"))
    ap.add_argument("--served-model", default="Amazon-FMR/Ergo")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--input", type=int, required=True)
    ap.add_argument("--output", type=int, default=32)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--tag", default="live")
    ap.add_argument("--timeout", type=int, default=7200)
    raise SystemExit(asyncio.run(run(ap.parse_args())))

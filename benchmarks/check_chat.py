"""Quick chat sanity check against a running Amazon-FMR/Ergo vLLM server."""
import json
import os
import time
import urllib.request

URL = os.environ.get("ERGO_API_URL", "http://127.0.0.1:8000").rstrip("/") + "/v1/chat/completions"
MODEL = os.environ.get("ERGO_SERVED_MODEL", "Amazon-FMR/Ergo")
HEADERS = {"Content-Type": "application/json"}
if os.environ.get("VLLM_API_KEY"):
    HEADERS["Authorization"] = "Bearer " + os.environ["VLLM_API_KEY"]

for prompt, expected in [
    ("What is 17 + 25? Reply with the number only.", "42"),
    ("What is the capital of Japan? Reply with the city name only.", "Tokyo"),
]:
    req = urllib.request.Request(
        URL,
        data=json.dumps(
            {
                "model": MODEL,
                "messages": [
                    {"role": "system", "content": "Answer briefly."},
                    {"role": "user", "content": prompt},
                ],
                "chat_template_kwargs": {"thinking": False},
                "max_tokens": 24,
                "temperature": 0,
            }
        ).encode(),
        headers=HEADERS,
    )
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=240) as r:
        obj = json.load(r)
    answer = obj["choices"][0]["message"].get("content") or ""
    print(
        json.dumps(
            {
                "prompt": prompt,
                "answer": answer,
                "elapsed_s": round(time.perf_counter() - started, 2),
                "usage": obj["usage"],
                "finish": obj["choices"][0]["finish_reason"],
                "match": expected.lower() in answer.lower(),
            }
        ),
        flush=True,
    )

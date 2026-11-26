
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import requests

URL = "http://localhost:11434"
MODEL = "qwen2.5:0.5b"
NUM_RUNS = 10

OUTPUT_DIR = Path(__file__).resolve().parent / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

session = requests.Session()

# Retrieve the exact model digest for reproducibility.
tags_response = session.get(f"{URL}/api/tags", timeout=30)
tags_response.raise_for_status()

models = tags_response.json()["models"]
model_info = next(
    model for model in models if model["name"] == MODEL
)
model_digest = model_info["digest"]

payload = {
    "model": MODEL,
    "prompt": "What is a database?",
    "stream": False,
    "keep_alive": "30m",
    "options": {
        "temperature": 0,
        "num_predict": 100,
    },
}

results = []

for run in range(1, NUM_RUNS + 1):
    response = session.post(
        f"{URL}/api/generate",
        json=payload,
        timeout=120,
    )
    response.raise_for_status()
    data = response.json()

    total_seconds = data["total_duration"] / 1e9
    load_seconds = data["load_duration"] / 1e9
    prefill_seconds = data["prompt_eval_duration"] / 1e9
    decode_seconds = data["eval_duration"] / 1e9

    prompt_tokens = data["prompt_eval_count"]
    generated_tokens = data["eval_count"]

    decode_tok_s = (
        generated_tokens / decode_seconds
        if decode_seconds > 0
        else 0
    )

    result = {
        "run": run,
        "model": MODEL,
        "model_digest": model_digest,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "total_latency_s": total_seconds,
        "load_duration_s": load_seconds,
        "prefill_duration_s": prefill_seconds,
        "decode_duration_s": decode_seconds,
        "decode_tok_s": decode_tok_s,
    }
    results.append(result)

    print(
        f"Run {run:02d} | "
        f"Latency: {total_seconds:.3f}s | "
        f"Decode: {decode_tok_s:.2f} tok/s"
    )

timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
output_path = OUTPUT_DIR / f"ollama_{timestamp}.csv"

with output_path.open("w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys(),
    )
    writer.writeheader()
    writer.writerows(results)

print(f"\nSaved {len(results)} runs to {output_path}")

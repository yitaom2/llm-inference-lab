
# LLM Inference Lab

A hands-on project for learning LLM inference, benchmarking,
and model serving infrastructure.

## Environment

- Hardware: Apple Silicon Mac, 16 GB unified memory
- Python: 3.11
- Inference runtime: Ollama
- Model: Qwen2.5 0.5B
- Backend: llama.cpp (via Ollama)

## Project Structure

- `benchmarks/`: LLM inference performance benchmarks
- `backends/`: Inference backend implementations (planned)
- `gateway/`: API gateway experiments (planned)
- `tests/`: Automated tests (planned)
- `experiments/`: Performance experiments (planned)
- `docs/`: Technical notes (planned)

## Setup

Create and activate a Python environment:

```bash
conda create -n llm-lab python=3.11
conda activate llm-lab
pip install -e .
```

Install Ollama and download the model:

```bash
ollama pull qwen2.5:0.5b
```

Make sure the Ollama server is running.

## Run Benchmark

```bash
python benchmarks/ollama_benchmark.py
```

The script runs 10 sequential inference requests and saves
the results to `benchmarks/results/` as a timestamped CSV file.

## Metrics

- **Prompt tokens**: Number of input tokens processed.
- **Generated tokens**: Number of output tokens generated.
- **Total latency**: Ollama-reported request processing time.
- **Load duration**: Time spent loading the model.
- **Prefill duration**: Time spent evaluating the input prompt.
- **Decode duration**: Time spent generating output tokens.
- **Decode throughput**: Generated tokens / decode duration.

Ollama reports durations in nanoseconds. The benchmark
converts them to seconds.

Total latency is measured by the Ollama server and does
not include the complete client-side HTTP round trip.

## Week 1 Findings

- Successfully ran Qwen2.5 0.5B locally on Apple Silicon.
- Confirmed GPU inference using `ollama ps`.
- Implemented a Python benchmark using the Ollama HTTP API.
- Observed approximately 28–110 generated tokens/second
  across different runs and system conditions.
- Verified that warm starts significantly reduce model
  loading overhead.
- Observed transient performance degradation during
  repeated inference requests.

### Key Concepts

**Tokenization:** Converts text into token IDs.

**Attention:** Allows token representations to incorporate
information from other permitted positions in the sequence.

**Prefill:** Processes the prompt through Transformer layers
and initializes the KV cache.

**Decode:** Generates output tokens autoregressively,
reusing and extending the KV cache.

## Next Steps

- Compare inference backends.
- Explore batching and concurrency.
- Study KV cache and inference optimization.
```

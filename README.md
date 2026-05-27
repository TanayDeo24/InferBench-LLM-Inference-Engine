# InferBench

InferBench is a Python framework for benchmarking and profiling inference performance of LLMs across modern inference runtimes and kernel backends.

- 🧩 Benchmark vLLM vs SGLang across TTFT, throughput, and inter-token latency with a single command
- ⚡️ Swap FlashInfer kernels vs default backends and measure the difference instantly
- 🔌 Plug in custom kernels via an extensible abstraction layer — no framework changes needed
- 🔬 Profile PagedAttention and RadixAttention KV-cache utilization with PyTorch profiler and Nsight
- 📊 Identify bottlenecks across MLC and ONNX inference backends with structured output and dashboards

[![Author](https://img.shields.io/badge/Author-Tanay_Deo-d0bfff?style=for-the-badge)](https://github.com/tanaydeo)
[![Results](https://img.shields.io/badge/ITL_Reduction-23%25-eefbe4?style=for-the-badge)](#profiling)

## Installation

Install InferBench with `pip`.

```bash
pip install -e .
```

For development:
```bash
pip install -e .[dev]
```

## Get started

The quickest way to try InferBench is with performance estimation. This feature predicts latency, throughput, and concurrency limits across backends, helping you identify optimal kernel and runtime configurations without running full benchmarks:

```bash
inferbench estimate \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --gpu A100 \  # GPU type is auto-detected if not provided and the local GPU is supported
  --input-len 1024 \
  --output-len 512
```

> [!NOTE]
> For gated models, request access on Hugging Face and export your token in advance:
> ```bash
> export HF_TOKEN=<your token>
> ```

More examples:

```bash
# Multi-GPU estimation with FlashInfer backend
inferbench estimate \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --input-len 2048 \
  --output-len 1024 \
  --gpu H100 \
  --num-gpus 8 \
  --kernel flashinfer

# Estimation with SLO constraints
inferbench estimate \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --input-len 1024 \
  --output-len 512 \
  --gpu H100 \
  --num-gpus 4 \
  --constraints "ttft:mean<300ms;itl:p95<50ms"
```

For guided setup, use interactive mode:

```bash
inferbench estimate --interactive
```

## Run your first benchmark

InferBench supports benchmarking with SGLang and vLLM, comparing default attention backends against FlashInfer kernels across key inference metrics (TTFT, throughput, inter-token latency).

Here is an example benchmarking SGLang with and without FlashInfer:

```bash
# SGLang — default backend vs FlashInfer, multiple TP/DP combinations
inferbench \
  --framework sglang \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --server-args "tp_size*dp_size=[(1,4),(2,2),(4,1)];chunked_prefill_size=[2048,4096,8192];attention_backend=[default,flashinfer]" \
  --client-args "max_concurrency=[50,100,200];num_prompts=1000" \
  --output-json sglang_results.json
```

This command will:

- Test 3 TP/DP combinations × 3 prefill sizes × 2 attention backends = 18 server configurations
- Test each against 3 concurrency values = 54 client configurations
- In total, 54 unique benchmarks will be run, with results saved in `sglang_results.json`

More examples:

```bash
# vLLM — FlashInfer vs default attention kernels
inferbench \
  --framework vllm \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --server-args "tensor_parallel_size*data_parallel_size=[(1,2),(2,1)];max_num_batched_tokens=[4096,8192,16384];attention_backend=[default,flashinfer]" \
  --client-args "max_concurrency=[32,64,128];num_prompts=1000;dataset_name=sharegpt" \
  --output-json vllm_results.json

# Cross-framework comparison — SGLang vs vLLM, throughput-optimized grid
inferbench \
  --framework sglang \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --server-args "tp_size*dp_size=[(1,8),(2,4),(4,2)];schedule_conservativeness=[0.3,0.6,1.0];chunked_prefill_size=range(2048,8193,2048)" \
  --client-args "max_concurrency=range(50,201,50);request_rate=[10,20,50]" \
  --gpus 8 \
  --output-json sglang_throughput.json
```

## Apply constraints

Not every benchmark result is useful. Apply SLO constraints so only configurations that meet your latency or throughput targets are returned.

```bash
# Latency-optimized with ITL constraint
inferbench \
  --framework vllm \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --server-args "tensor_parallel_size*data_parallel_size=[(1,2),(2,1)];max_num_seqs=[16,32,64]" \
  --client-args "max_concurrency=[8,16,32];num_prompts=500" \
  --constraints "ttft<200ms;itl:p99<10ms" \
  --output-json latency_optimized.json
```

InferBench supports constraints on key performance metrics using mean, median, p95, or p99 values. Constraint syntax:

```bash
# Time to first token constraints
--constraints "ttft<300ms"                    # Mean TTFT under 300ms
--constraints "ttft:median<200ms"             # Median TTFT under 200ms
--constraints "ttft:p95<500ms"                # 95th percentile under 500ms

# Inter-token latency constraints
--constraints "itl:mean<20ms"                 # Mean ITL under 20ms
--constraints "itl:p99<50ms"                  # 99th percentile under 50ms

# End-to-end latency constraints
--constraints "e2e_latency:p95<2s"           # 95th percentile under 2s

# Combined constraints
--constraints "ttft:median<300ms;itl:p95<10ms;e2e_latency:p95<2s"
```

## Profiling

InferBench integrates PyTorch profiler and Nsight to trace KV-cache behavior at the kernel level, exposing bottlenecks that benchmark numbers alone won't reveal.

```bash
# Profile PagedAttention KV-cache utilization (vLLM)
inferbench profile \
  --framework vllm \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --attention paged \
  --profiler pytorch \
  --output-dir profiles/paged_attention/

# Profile RadixAttention KV-cache utilization (SGLang)
inferbench profile \
  --framework sglang \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --attention radix \
  --profiler nsight \
  --output-dir profiles/radix_attention/

# Compare MLC vs ONNX backends
inferbench profile \
  --backend mlc \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --profiler pytorch \
  --output-dir profiles/mlc/

inferbench profile \
  --backend onnx \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --profiler pytorch \
  --output-dir profiles/onnx/
```

Profiling surface exposed by InferBench:

- **KV-cache hit/miss rates** per layer and per request batch
- **Kernel launch latency** broken down by attention, FFN, and sampling stages
- **Memory bandwidth utilization** across GPU SM occupancy traces
- **Per-token timeline** correlating TTFT, decode steps, and cache evictions

Integrating FlashInfer kernels and tuning RadixAttention cache reuse reduced mean inter-token latency by **23%** on A100 across representative ShareGPT workloads.

## Custom kernel backends

InferBench provides an extensible abstraction layer so custom attention kernels can be plugged into either runtime without forking the framework.

```bash
# Register a custom kernel and benchmark it against FlashInfer
inferbench \
  --framework sglang \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --kernel-plugin ./kernels/my_flash_attn.py \
  --server-args "tp_size=[1,2,4];chunked_prefill_size=[4096,8192]" \
  --client-args "max_concurrency=[50,100];num_prompts=500" \
  --output-json custom_kernel_results.json

# Side-by-side: custom kernel vs FlashInfer vs default
inferbench \
  --framework vllm \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --server-args "attention_backend=[default,flashinfer,custom];tensor_parallel_size=[1,2]" \
  --client-args "max_concurrency=[32,64];num_prompts=1000" \
  --output-json kernel_comparison.json
```

## Visualize benchmark results

InferBench saves benchmark results in JSON format. Since raw numbers are hard to interpret, it provides an interactive visualization tool with Pareto frontier analysis.

```bash
# Visualize results with Pareto frontier analysis
inferbench visualize --data-file results.json --port 8080

# Combine multiple result files for cross-framework comparison
inferbench visualize --data-file "sglang_results.json,vllm_results.json" --port 8080
```

Open your browser at `http://localhost:8080/pareto_llm_dashboard.html`. The dashboard allows you to:

- Compare vLLM vs SGLang results side by side
- Explore trade-offs between kernel backends (e.g., FlashInfer vs default)
- Identify the best-performing configurations for your workload

> [!NOTE]
> This feature is still experimental. Profile trace visualization (PyTorch / Nsight) will be added in a future release.

## Tune inference parameters

InferBench exposes both server- and client-side parameters, using native arguments from each framework so any flag supported by vLLM or SGLang can be swept.

### SGLang
- `tp_size*dp_size`: Tensor/Data parallelism combinations
- `chunked_prefill_size`: Prefill chunk size for throughput
- `schedule_conservativeness`: Request scheduling aggressiveness
- `schedule_policy`: Scheduling policy (fcfs, priority)
- `attention_backend`: Attention kernel (`default`, `flashinfer`)

### vLLM
- `tensor_parallel_size`: Tensor parallelism degree
- `max_num_batched_tokens`: Maximum batch size in tokens
- `max_num_seqs`: Maximum concurrent sequences
- `attention_backend`: Attention kernel (`default`, `flashinfer`)

### Client parameters
- `max_concurrency`: Maximum concurrent requests
- `num_prompts`: Total number of requests to send
- `dataset_name`: Dataset for request generation (`sharegpt`, `random`)
- `random_input/random_output`: Random sequence lengths

### Supported GPUs

H100, H200, A100, L20, L40, B100, B200 with accurate TFLOPS specifications.

## Development

```bash
# Code formatting and linting
ruff format
ruff check

# Type checking
mypy src/
```

## Acknowledgements

This project builds on the following open-source projects:

- [vllm-project/vllm](https://github.com/vllm-project/vllm) for production-level LLM backend and benchmark client code
- [sgl-project/sglang](https://github.com/sgl-project/sglang) for production-level LLM backend and benchmark client code
- [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) for optimized attention kernels

---

Built by [Tanay Deo](https://github.com/tanaydeo).

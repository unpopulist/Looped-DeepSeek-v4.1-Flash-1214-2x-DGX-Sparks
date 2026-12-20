![Looped DeepSeek-V4.1-Flash-1214 Banner](./assets/looped-ds41-banner.jpg)

# Looped DeepSeek-V4.1-Flash-1214 on 2× NVIDIA DGX Sparks

Native **recurrent-depth LoRA (`sushi-dsv41-loop-v1`)** runtime (`zig/patches-upstream/0900-dsv41-recurrent-depth-loop.patch` + `0901-dsv41-adaptive-loop-mode.patch`) + two-rank launcher hooks rebased cleanly on **MiaAI-Lab `v1.5.2`** (`0001`–`0118` + `0900`–`0901`), paired with our on-policy trained **`1214` LoopLoRA** weights on Hugging Face: **[`unpopulist/DS4.1-Flash-1214-LoopLoRA`](https://huggingface.co/unpopulist/DS4.1-Flash-1214-LoopLoRA)**.

---

## What It Is & What It Does

- **Recurrent-Depth Core (`layers 24–35`):** Runs the middle 12 transformer layers for **`T=2` or `T=3` passes** per token with learned per-stream entry gates (`entry.safetensors`, rank `128`) and low-rank residual adapters (`rank=16`, `scale=2.0`) on core (`L24–35`) + 2 coda layers (`L36–37`), keeping readout layers **`L38–39` frozen** so DeepSeek's `DSpark` speculative drafter and `<think>` closing remain intact.
- **Zero-Training LoopCD (`LOOP_CD_OMEGA=0.15`):** Hidden-state contrastive decoding (`arXiv:2610.02185`) between pass 3 and pass 2 boosts hard coding/reasoning accuracy while reducing median output length.
- **Adaptive Per-Request Effort Gating (`0901`, `LOOP_MODE=effort`):** Loops (`T=3 + LoopCD`) only on `high` / `xhigh` / `max` reasoning effort (`~65.5 tok/s` warm code), while `none` / `low` / `medium` and non-thinking requests run straight through stock `T=1` (`102–112 tok/s`) with isolated prefix KV caches and two-rank lockstep switching. Also supports `LOOP_MODE=effort_think` (auto-gearshifts to `T=1` after `</think>`), `auto`, `think`, and `always`.
- **Full 2× DGX Spark Stack (`v1.5.2`):** Zero-rebuild engine memory reclaim (`~3.5–5.2 GiB/Spark` saved via `ENGINE_NCCL_TRIM=1`, `ENGINE_MALLOC_TUNING=1`, `ARENA=pack`, `EX_STACKS=1`, `STREAM_LAZY=1`), dual-rail 200 GbE RoCE (`ext-verbs/TD inline`), `1,048,576`-token (1M) native context across 4 slots, Engram `io_uring` hardening, `skip_ix` L2 prefetch inside looped passes, streaming GPU vision sidecar, and `262K` default `max_tokens`.

---

## Verified Benchmarks (2× DGX Sparks, `EXL3 2.9bpw 1214-DERISKED`)

| Benchmark | Stock `1214-DERISKED` (`T=1`) | `v41-1214` (`T=3, ω=0.0`) | **`v1.5.1 + v41-1214` (`T=3, LoopCD ω=0.15`)** | Delta vs Stock |
|---|---:|---:|---:|---|
| **Val NLL (24 rows)** | `0.4404` | `0.4023` | **`0.4023`** | **`-0.0381` nats** |
| **Zero-Identity Parity (`T=3`)** | Reference | PASS | **PASS** | Exact greedy parity verified |
| **`tool_gate.py` (20 strict)** | `20/20` (`30.1s`) | `20/20` (`42.9s`) | **`20/20`** (`41.3s`, `0` derailments) | Zero tool/schema regression |
| **`LiveCodeBench v6 all33 @ 32K`** | `29/33` (`87.9%`) | `29/33` (`87.9%`) | **`30/33` (`90.9%`)** | **`+3.0%` (`+1` win, `0` regressions)** |
| ↳ **LCB v6 Hard (`25` items)** | `21/25` (`84.0%`) | `21/25` (`84.0%`) | **`22/25` (`88.0%`)** | **`+4.0%`** |
| ↳ **LCB v6 Medium (`8` items)** | `8/8` (`100%`) | `8/8` (`100%`) | **`8/8` (`100%`)** | `—` |
| ↳ **LCB v6 AtCoder (`24` items)** | `20/24` (`83.3%`) | `21/24` (`87.5%`) | **`21/24` (`87.5%`)** | **`+4.2%`** (solved `abc390_g`) |
| ↳ **LCB v6 LeetCode (`9` items)** | `9/9` (`100%`) | `8/9` (`88.9%`) | **`9/9` (`100%`)** | `—` |
| ↳ **LCB v6 Median Tokens (all 33)** | `10,483` | `10,360` | **`9,855`** | **`-6.0%` fewer tokens** |
| **`Agentic19` (8K cap, 4 slots)** | `12/19` (`63.2%`) | `11/19` (`57.9%`) | — | Statistical tie (`-1,643` total toks) |
| **Single-Stream Code (`T=1`, `off`/`low`/`med`)** | `~102–112 tok/s` | `46–52 tok/s` (`always`) | **`102–112 tok/s`** (`LOOP_MODE=effort`) | Full stock speed preserved |
| **Single-Stream Code (`T=3`, `high`/`max`)** | `~102–112 tok/s` | `46–52 tok/s` | **`~65.5 tok/s`** (`v1.5.1` graphed) | `3×` passes through `L24–35` |

### Multi-Stream Decode & Prefill (`tools/bench.py`, `LOOP_MODE=effort`)

`DSpark` speculative acceptance stays **`0.53` (`T=3`) vs `0.52` (`T=1`)**.

| Concurrency (512-tok prose, `temp=0`) | `T=1` (`off`/`low`/`med`) Agg / Per-Stream | `T=3 + LoopCD 0.15` (`high`/`max`) Agg / Per-Stream |
|---|---:|---:|
| **×1** | **`56.4`** / `56.4 tok/s` (`0.21s` TTFT) | **`38.4`** / `38.4 tok/s` (`0.44s` TTFT) |
| **×2** | **`87.4`** / `44.6 tok/s` | **`57.2`** / `29.1 tok/s` |
| **×3** | **`111.0`** / `38.5 tok/s` | **`71.3`** / `24.5 tok/s` |
| **×4** | **`126.4`** / `33.0 tok/s` | **`83.4`** / `21.3 tok/s` |

| Uncached Prefill (`T=1`) | `2K` | `8K` | `32K` | `64K` |
|---|---:|---:|---:|---:|
| **Prefill tok/s (TTFT)** | **`2,213`** (`0.88s`) | **`2,660`** (`2.88s`) | **`2,794`** (`11.01s`) | **`2,881`** (`21.29s`) |

---

## Quickstart

```bash
# 1. Clone the loop branch
git clone -b loop https://github.com/unpopulist/Looped-DeepSeek-v4.1-Flash-1214-2x-DGX-Sparks.git
cd Looped-DeepSeek-v4.1-Flash-1214-2x-DGX-Sparks

# 2. Download and unpack the primary v41-1214-step000060 adapter (~111 MiB)
mkdir -p ./adapters
curl -fL https://huggingface.co/unpopulist/DS4.1-Flash-1214-LoopLoRA/resolve/main/v41-1214-step000060.tar.gz \
  | tar -xzf - -C ./adapters

# 3. Configure scripts/local.sh (copy from scripts/local.sh.example) and build once
./scripts/prepare.sh

# 4. Launch at T=3 + LoopCD (omega=0.15) on high/max effort, stock T=1 speed otherwise
POOL_TOKENS=1048576 \
LOOP_DIR="$(pwd)/adapters/v41-1214-step000060" \
LOOP_PASSES=3 \
LOOP_MODE=effort \
LOOP_CD_OMEGA=0.15 \
./start.sh
```

To persist these defaults across restarts, add `POOL_TOKENS=1048576`, `LOOP_DIR=...`, `LOOP_PASSES=3`, `LOOP_MODE=effort`, and `LOOP_CD_OMEGA=0.15` to `scripts/local.sh`.

---

## Credits & Acknowledgments

- **[@jasontitus](https://github.com/jasontitus) (`sliderforthewin`)** — Creator of the Looped DeepSeek-V4.1-Flash recurrent-depth LoRA method, `v4.1` two-stage grafting recipe (frozen `L38–39` readout), [`jasontitus/mlx-stq-trainer`](https://github.com/jasontitus/mlx-stq-trainer), [`jasontitus/dsv41-loop-eval`](https://github.com/jasontitus/dsv41-loop-eval), and the original `1017` checkpoint [`sliderforthewin/Looped-DeepSeek-V4.1-Flash`](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash).
- **[@Mikehutu](https://github.com/Mikehutu)** — Creator of the native Zig/CUDA `TensorFold` recurrent-depth loop port for 2× DGX Sparks ([`Mikehutu/Looped-DeepSeek-v4.1-Flash-2x-DGX-Sparks`](https://github.com/Mikehutu/Looped-DeepSeek-v4.1-Flash-2x-DGX-Sparks)), adapted here for `1214` + `v1.5.1`.
- **LoopCD Authors** — Hidden-state contrastive decoding across recurrent passes ([`arXiv:2610.02185`](https://arxiv.org/abs/2610.02185)).
- **DeepSeek** — Base model [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).
- **Ash Hart ([`ashhart/TensorFold`](https://github.com/ashhart/TensorFold))** — Native Zig + CUDA EXL3 inference engine.
- **MiaAI-Lab ([`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks))** — Upstream `v1.5.1` 2× DGX Spark serving stack, `DERISKED-EXL3-v3-2.9bpw` quantization, and all contributors in [`CREDITS.md`](./CREDITS.md).
- **Trainer & Format Lineage** — [`UnstableLlama/exl3-qlora`](https://github.com/UnstableLlama/exl3-qlora), **Turboderp** ([`ExLlamaV3`](https://github.com/turboderp-org/exllamav3)), and [`beamivalice/sushi`](https://github.com/beamivalice/sushi) (`PR #280`).
- **Christopher Owen ([`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f))** — `tool_gate.py` 20-case strict tool-calling verification suite.

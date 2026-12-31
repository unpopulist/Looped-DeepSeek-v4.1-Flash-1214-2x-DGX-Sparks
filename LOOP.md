![Looped DeepSeek-V4.1-Flash-1214 Banner](./assets/looped-ds41-banner.jpg)

# Looped DeepSeek-V4.1-Flash-1214 on 2× NVIDIA DGX Sparks

Native **recurrent-depth LoRA (`sushi-dsv41-loop-v1`)** runtime (`zig/patches-upstream/0900`–`0905`) + two-rank launcher hooks rebased cleanly on **MiaAI-Lab `v1.7.2`** (`0001`–`0201` + `0900`–`0905`), paired with our on-policy trained **`1214` LoopLoRA** weights on Hugging Face: **[`unpopulist/DS4.1-Flash-1214-LoopLoRA`](https://huggingface.co/unpopulist/DS4.1-Flash-1214-LoopLoRA)**.

---

## What It Is & What It Does

- **Recurrent-Depth Core (`0900`, `layers 24–35`):** Runs the middle 12 transformer layers for **`T=2` or `T=3` passes** per token with learned per-stream entry gates (`entry.safetensors`, rank `128`) and low-rank residual adapters (`rank=16`, `scale=2.0`) on core (`L24–35`) + coda layers (`L36–37` or `L36–39`), keeping readout layers **`L38–39` frozen** so DeepSeek's `DSpark` speculative drafter and `<think>` closing remain intact.
- **Zero-Training LoopCD (`LOOP_CD_OMEGA=0.15`, `LOOP_CD_T2_OMEGA=0.0`):** Hidden-state contrastive decoding (`arXiv:2610.02185`) between pass 3 and pass 2 boosts hard coding/reasoning accuracy while reducing median output length.
- **Loop CUDA Kernel Contracts & Fork Guard (`0902`, reconciled with upstream `0134`–`0135`):** Registers the 7 `dsv41_loop_*` CUDA kernel contracts and adds a `settleOpenForks` guard alongside Mia `v1.6.1`'s upstream CUDA graph capture resilience (`0134`) and prompt-window prefetch stream join (`0135`).
- **Tiered `<think>`-Only Phase-Gating, Mixed-Depth Batching, Per-Depth Calibration & Per-Tier `EXPERT_TOPP` (`0901` + `0903`):**
  - `LOOP_MODE=effort_think` (recommended): `none`/`low`/`medium` $\to$ stock `T=1`; `high` $\to$ `T=2` (`LOOP_HIGH=2`, `LOOP_CD_T2_OMEGA=0.0`) inside `<think>`; `xhigh`/`max` $\to$ `T=3 + LoopCD 0.15` inside `<think>`; **all tiers drop straight to stock `T=1` after `</think>`**.
  - Measures and caches separate `calib-zig-*.json` verify cost tables per depth (`T=1`: `23.7 ms`, `T=2`: `31.0 ms`, `T=3`: `38.5 ms`) with `GRAPHS_MAX=36` so all three depth graph families stay resident simultaneously, plus optional `EXPERT_TOPP_{OFF,T1,T2,T3}` overrides.
- **Dynamic Rank & `wo_a`-Free 7-Site Loader (`0904`):** Supports dynamic `lora_rank` (`1..256`), `entry_rank` (`1..512`), 7-site `wo_a`-free or 8-site adapters, and both `"trainer"` and `"sushi"` `lora_round` manifests.
- **Fused Rank-16 LoRA B-Projection & `shared_w2` Residual-Add Kernels (`0905`):** Custom shared-memory/register CUDA kernels (`dsv41_loop_lora_r16_b_bf16/f32`, `loop_lora_add`) replace `K=16` cuBLASLt GEMMs on decode (`m<=64`) and fuse `shared_w2` LoRA B + residual accumulate (eliminating intermediate `sh_y` DRAM round-trips; automatic cuBLASLt fallback for `rank != 16` or `m > 64`). Combined with Mia `v1.6.1` `0131`–`0132`, single-stream 640-tok code decode rises to **`97.6` (`low` `T=1`) / `61.9` (`high` `T=2`) / `52.6` (`max` `T=3`) tok/s** (`+11.4%` / `+14.5%` / `+5.9%`).
- **Full 2× DGX Spark Stack (`v1.7.2`):** Includes opt-in `PREFILL_FAST=1|2` (`0197`–`0201`), `KV_FP4=1` 4-bit MLA KV (`0184`), `ROCE_WFE=1` idle-CPU parking (`0183`), `ENGRAM_ASYNC=1` async `io_uring` workers (`0190`), hot-vocab `DS_HEAD` + `STOP_MODEL` (`0185`–`0189`), `COPY_MAX_ROWS=64` + `lin2` multi-tile (`0194`), `L2PF_X_MB=9`, bit-exact `C=1` decode turbo (`0131`), CUDA `_fuse_dec`/`rot_in` (`0132`), graph capture resilience (`0134`–`0135`), DSML/tool fixes (`0123`/`0124`/`0133`/`0136`/`0191`–`0193`/`0196`), `1,048,576`-token (1M) native context across 4 slots, `LOOP_GUARD=1` repetition guard, multi-stage BuildKit Docker build, and streaming GPU vision sidecar (`VISION_ON_WORKER=auto`).

---

## Architecture Overview

![Looped DeepSeek-V4.1-Flash-1214 Architecture](./assets/looplora-architecture.jpg)

---

## Verified Benchmarks (2× DGX Sparks, `EXL3 2.9bpw 1214-DERISKED`)

| Benchmark | Stock `1214-DERISKED` (`T=1`) | Pre-Patch `v1` (`0900`–`0901`, `T=3`) | **Patched (`0900`–`0905`, `effort_think`)** | Delta vs Stock |
|---|---:|---:|---:|---|
| **`LiveCodeBench v6 lcb53 @ 64K`** | *(FP8 Stock `lcb53`: `49/53` `92.5%`)* | — | **`50/53` (`94.34%`)** | **Beats unlooped FP8 (`+1.89 pp`, `14/14` LeetCode)** |
| **`LiveCodeBench v6 all33 @ 64K`** | *(FP8 Stock `lcb53`: `92.5%`)* | — | **`32/33` (`97.0%`, `0` wrong, `1` cap hit)** | **`24/25` (`96%`) Hard, `9/9` LeetCode** |
| **`SixCat challenge-v2 @ 64K, max` (`T=3`)** | *(OpenRouter FP8/FP4: `103/120` `85.83%`)* | — | **`99/120` (`82.50%`)** | **`100%` Math / `100%` Inst / `85%` Tools (`+15 pp` vs OpenRouter)** |
| **`LiveCodeBench v6 all33 @ 32K` (`high`)** | `29/33` (`87.9%`) | **`30/33` (`90.9%`)** | **`30/33` (`90.9%`)** | **`+3.0%` (`+4.0%` Hard, `-6.0%` median tok)** |
| **`Agentic19` @ 64K (`high` / `T=2`)** | *(FP8 Stock: `15/19` `78.9%`)* | — | **`18/19` (`94.7%`, `19/19` public pass)** | **`+15.8 pp` over FP8 Stock** |
| **`Agentic19` @ 8K cap (`high` / `T=2`)** | `12/19` (`63.2%`) | `11/19` (`57.9%`, `79.4 tok/s`) | **`13/19` (`68.4%`, `110.6 tok/s`)** | **`+5.2 pp` vs Stock (`+39%` faster vs pre-patch)** |
| **Val NLL (24 rows)** | `0.4404` | `0.4023` | **`0.4023`** | **`-0.0381` nats** |
| **Zero-Identity Parity (`T=3 == T=1`)** | Reference | PASS | **PASS** | Bit-exact greedy parity verified |
| **`tool_gate.py` (20 strict)** | `20/20` (`30.1s`) | `20/20` (`41.3s`–`100s`) | **`20/20`** (**`28.4s`**, `0` derailments) | **`3.5×` faster**, zero tool/schema regression |
| **4-Slot Mixed-Effort CUDA Graph Audit** | — | — | **`0` graph drops / cache clears** | Short-prefill `l2pf` + mixed-depth verified |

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

# 4. Launch with tiered <think>-only looping (T=2 on high, T=3+LoopCD on xhigh/max, stock T=1 otherwise & after </think>)
POOL_TOKENS=2097152 \
VISION_ON_WORKER=auto \
LOOP_DIR="$(pwd)/adapters/v41-1214-step000060" \
LOOP_PASSES=3 \
LOOP_MODE=effort_think \
LOOP_HIGH=2 \
LOOP_CD_OMEGA=0.15 \
LOOP_CD_T2_OMEGA=0.0 \
LOOP_GUARD=1 \
./start.sh
```

To persist these defaults across restarts, add `POOL_TOKENS=2097152`, `VISION_ON_WORKER=auto`, `LOOP_DIR=...`, `LOOP_PASSES=3`, `LOOP_MODE=effort_think`, `LOOP_HIGH=2`, `LOOP_CD_OMEGA=0.15`, `LOOP_CD_T2_OMEGA=0.0`, and `LOOP_GUARD=1` to `scripts/local.sh`.

---

## Credits & Acknowledgments

- **[@jasontitus](https://github.com/jasontitus) (`sliderforthewin`)** — Creator of the Looped DeepSeek-V4.1-Flash recurrent-depth LoRA method, `v4.1` two-stage grafting recipe (frozen `L38–39` readout), [`jasontitus/mlx-stq-trainer`](https://github.com/jasontitus/mlx-stq-trainer), [`jasontitus/dsv41-loop-eval`](https://github.com/jasontitus/dsv41-loop-eval), and the [`sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214`](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214) release.
- **[@0xmagnus](https://huggingface.co/0xMagnus)** — `<think>`-only phase-gating and `wo_a`-free 7-site `r=24` adapter layout lineage ([`0xMagnus/Looped-DeepSeek-V4.1-Flash-1214`](https://huggingface.co/0xMagnus/Looped-DeepSeek-V4.1-Flash-1214)).
- **[@Blackwellboy](https://github.com/Blackwellboy)** — Inspiration for per-tier routed MoE `EXPERT_TOPP` tuning knobs ([`dsv41-1214-oceans12-be`](https://github.com/Blackwellboy/dsv41-1214-oceans12-be)).
- **[@WujiangSH](https://github.com/WujiangSH) & [@Mikehutu](https://github.com/Mikehutu)** — Creator of the native Zig/CUDA `TensorFold` recurrent-depth loop port and fused rank-16 LoRA B-projection + residual-add kernel inspiration for 2× DGX Sparks ([`Mikehutu/Looped-DeepSeek-v4.1-Flash-2x-DGX-Sparks`](https://github.com/Mikehutu/Looped-DeepSeek-v4.1-Flash-2x-DGX-Sparks)), adapted here for `1214` + `v1.6.1+0136`.
- **LoopCD Authors** — Hidden-state contrastive decoding across recurrent passes ([`arXiv:2610.02185`](https://arxiv.org/abs/2610.02185)).
- **DeepSeek** — Base model [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).
- **Ash Hart ([`ashhart/TensorFold`](https://github.com/ashhart/TensorFold))** — Native Zig + CUDA EXL3 inference engine.
- **MiaAI-Lab ([`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks))** — Upstream `v1.6.1+0136` 2× DGX Spark serving stack, `DERISKED-EXL3-v3-2.9bpw` quantization, and all contributors in [`CREDITS.md`](./CREDITS.md).
- **Trainer & Format Lineage** — [`UnstableLlama/exl3-qlora`](https://github.com/UnstableLlama/exl3-qlora), **Turboderp** ([`ExLlamaV3`](https://github.com/turboderp-org/exllamav3)), and [`beamivalice/sushi`](https://github.com/beamivalice/sushi) (`PR #280`).
- **Christopher Owen ([`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f))** — `tool_gate.py` 20-case strict tool-calling verification suite.

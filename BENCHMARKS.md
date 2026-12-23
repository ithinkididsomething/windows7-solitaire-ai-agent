# Windows 7 Solitaire AI Agent — Benchmarks & Live Data

> Measured directly on **2026-12-23** against commits `a9e369d` (sideways-shuffle loop fix) and `e0f8ee2` (compressed tall-stack border detection). Strictly non-clairvoyant simulation (`hide_unseen=True`); `real_gui` and `simulation` games are strictly separated in `data/solitaire_ai.db`.

## Executive Highlights

| Milestone | Measured Result |
| --- | --- |
| **Draw-1 Win Rate (`beam`, post-fix `a9e369d`)** | **15 / 30 = 50.0%** (95% Wilson CI: `[33.2%, 66.8%]`, **+23.3 pp** vs pre-fix `26.7%`) |
| **First Verified Real Windows 7 Solitaire Win** | `rea_1798035084730_d8f21e50` — **52 / 52 foundations in 62 moves (51.0 s)** |
| **Decision Latency (Sim / Live GUI)** | Sim `P50=20.1ms`, `P95=20.3ms`, `max=24.9ms` · Live GUI `P50=65.2ms`, `P95=65.5ms` (`n=1,663`) |
| **Search Throughput (`beam`, post-fix)** | **22,383 states/sec** |
| **CV Tall-Stack Board (`king_debug_live.png`)** | **33 / 33 tableau face-up cards, 0 warnings** |
| **Tests** | **67 passed in 23.90s** |

## Solver Comparison — Same 30 Draw-1 Deals (`seeds 96000..96029`)

| Engine | Wins | Win Rate | 95% Wilson CI | Avg Found. | Avg Revealed | Avg Moves / Win | P50 (ms) | P95 (ms) | Max (ms) | States / sec |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `greedy` | 0 / 30 | 0.0% | `[0.0%, 11.4%]` | 3.47 | 6.03 | — | 0.15 | 0.39 | 0.77 | 11,397 |
| `nested_rollout` | 0 / 30 | 0.0% | `[0.0%, 11.4%]` | 2.90 | 4.90 | — | 3.11 | 7.51 | 14.75 | 5,777 |
| `beam` *(pre-`a9e369d`)* | 8 / 30 | 26.7% | `[14.2%, 44.4%]` | 23.63 | 15.23 | 186.3 | 20.18 | 20.44 | 32.91 | 18,064 |
| `uct_v0_18ms` | 9 / 30 | 30.0% | `[16.7%, 47.9%]` | 25.33 | 14.70 | 183.8 | 19.09 | 20.14 | 253.19 | 1,377 |
| **`beam` *(post-`a9e369d`)*** | **15 / 30** | **50.0%** | **`[33.2%, 66.8%]`** | **30.87** | **15.90** | **137.2** | **20.14** | **20.31** | **24.90** | **22,383** |

## SQLite Memory Store (`data/solitaire_ai.db`)

- **Games:** `126` (`100` simulation Draw-1: `12` wins; `11` real_gui Draw-1: **`1` win**; `15` real_gui Draw-3: `0` wins)
- **Verified live decisions:** `1,663` (avg `47.19ms`, `P50=65.2ms`, `P95=65.5ms`, `P99=65.9ms`, `max=103.3ms`, avg `909.6` nodes, avg depth `7.75`)
- **Experience buffer:** `16,479` · **Strategic patterns:** `85` · **Model versions:** `4` (`v0_heuristic` active; `v1_sim_g25` archived; `v2..v4` auto-rejected)
- **Live action breakdown:** Draw `778` (46.8%), To Foundation `299` (18.0%), T2T Move `214` (12.9%), Waste→Tableau `192` (11.5%), Reveal `106` (6.4%), Recycle `52` (3.1%), F2T `22` (1.3%)

## Raw Files

- `captures/fresh_benchmark_draw1.json` (pre-`a9e369d`)
- `captures/beam_post_a9e369d.json` (post-`a9e369d`)
- `data/solitaire_ai.db` (SQLite 4-layer memory)

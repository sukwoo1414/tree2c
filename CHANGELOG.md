# Release notes

## 1.1.0 (2027-01-02)

Results are unchanged: bit-identical to the original library, as in 1.0.0.

### Performance

Mean change of latency against 1.0.0 over 57 XGBoost, LightGBM and scikit-learn models with 10 to 1,000 trees, default options:

| Machine | Back-to-back | After reading 1 MB (L2 cache flushed) | After cache flush |
|---|---:|---:|---:|
| x86-64 (AMD Ryzen 5 PRO 4650G) | −45% | −25% | −20% |
| ARM64 (Neoverse V3), 1.0.0 with 10 chains | −38% | −35% | −16% |

Benchmark models (x86-64, [docs/BENCHMARK.md](docs/BENCHMARK.md) §1 of each release), 1.0.0 → 1.1.0:

| Model | Back-to-back (µs) | After cache flush (µs) | Object size (KB) |
|---|---:|---:|---:|
| xgb_reg | 2.77 → 1.73 | 34.4 → 25.8 | 282 → 286 |
| xgb_bin | 2.60 → 1.72 | 34.9 → 28.1 | 686 → 323 |
| xgb_multi | 2.74 → 1.97 | 38.3 → 27.2 | 283 → 288 |
| lgb_bin | 9.04 → 4.33 | 81.1 → 41.6 | 797 → 583 |
| lgb_cat | 4.31 → 2.09 | 31.0 → 20.0 | 283 → 199 |
| skl_rf | 4.36 → 1.39 | 22.3 → 21.0 | 5,211 → 5,215 |
| skl_hgb | 3.18 → 1.70 | 23.7 → 21.4 | 199 → 182 |

- `build` with default options: 2 to 4 times faster.
- Slower than 1.0.0 in back-to-back calls: some models with 10 to 30 trees, by up to 14% (x86-64).
- Slower than 1.0.0 after cache flush: a few models, by up to 23% (x86-64) and 19% (ARM64).

What changed in the generated code:
- New layout `packed` for models with categorical nodes and for large models: 32-bit nodes that compare one-byte ranks.
- `cbt` and `flat` compare integers in place of floats. No conditional jump per tree node.
- Nodes that are read one after the other share cache lines (`packed`, `flat`); `cbt` prefetches the nodes a few levels ahead.
- 12 trees are walked together for every model.

### Changed
- `--chains` takes a number only (default 12). `--chains auto` and the timed choice between chain counts are removed.
- Manifest: fields `candidates` and `failed_candidates` removed.
- `--work DIR`: files go to `DIR/STEM_build`.

### Fixed
- Headers stopped with `#error` under gcc in GNU mode when half-precision instructions were enabled (ARM64 `-march=native`, x86 `-march=sapphirerapids`).

## 1.0.0 (2026-12-28)

First release.

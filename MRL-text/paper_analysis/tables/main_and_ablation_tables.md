# Main & Ablation Summary Tables (scale ×100)

## Main Table — BERT-base (d=768)

| Method | STS | Ret. | Cls. | Low3 | Avg | Note |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| MRL | 70.98 | 51.73 | 54.24 | 57.08 | 61.39 |  |
| ESE | 69.99 | 50.30 | 53.95 | 56.49 | 60.51 |  |
| MIPIC | 71.31 | 51.94 | 54.42 | 57.75 | 61.64 |  |
| SpecMRL | 72.32 | 52.04 | 56.31 | 59.68 | 62.72 |  |
| **FlagMRL** | **72.83** | **52.68** | **56.32** | **59.94** | **63.10** | λ=3.0 (old log; re-run at λ=1.0 pending) |

## Main Table — BGE-M3 (d=1024)

| Method | STS | Ret. | Cls. | Low3 | Avg | Note |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| MRL | 79.54 | 56.62 | 59.46 | 64.02 | 68.07 |  |
| ESE | 76.12 | 53.88 | 57.08 | 61.26 | 65.13 |  |
| MIPIC | 78.44 | 56.12 | 59.08 | 63.50 | 67.33 |  |
| SpecMRL | 79.07 | 58.16 | 58.05 | 64.23 | 67.78 |  |
| **FlagMRL** | **79.83** | **60.83** | **61.43** | **66.40** | **69.78** |  |

## Main Table — Qwen3-0.6B (d=1024)

| Method | STS | Ret. | Cls. | Low3 | Avg | Note |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| MRL | 73.35 | 62.02 | 57.31 | 61.16 | 65.80 | fp16 (old log; bf16 re-run pending) |
| ESE | 65.01 | 50.06 | 52.34 | 53.98 | 57.66 |  |
| MIPIC | 72.65 | 58.27 | 56.90 | 60.29 | 64.49 |  |
| SpecMRL | 72.01 | 60.90 | 55.79 | 60.75 | 64.46 |  |
| **FlagMRL** | **74.86** | **62.97** | **57.59** | **63.07** | **66.81** | λ=3.0 (old log; re-run at λ=1.0 pending) |

## Ablation (a) — Component Leave-One-Out (`BGE-M3`)

| Variant | STS | Ret. | Cls. | Low3 | Avg | Δ Avg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FlagMRL (Full) | 79.83 | 60.83 | 61.43 | 66.40 | 69.78 | — |
| `w/o` RSD | 79.28 | 60.61 | 61.51 | 65.89 | 69.50 | `-0.28` |
| `w/o` Flag-RSGD *(Static PCA)* | *tbd* | *tbd* | *tbd* | *tbd* | *tbd* | *tbd* |
| `w/o` Flag Basis *(MRL + RSD)* | *tbd* | *tbd* | *tbd* | *tbd* | *tbd* | *tbd* |
| Vanilla MRL | 79.54 | 56.62 | 59.46 | 64.02 | 68.07 | `-1.71` |

## Ablation (b) — Basis Initialization (`BGE-M3`, `lr_u=0.05`, `λ_rsd=1.0`)

| Init | STS | Ret. | Cls. | Low3 | Avg |
| --- | ---: | ---: | ---: | ---: | ---: |
| Identity ($I_d$) | *tbd* | *tbd* | *tbd* | *tbd* | *tbd* |
| Random (Haar) | *tbd* | *tbd* | *tbd* | *tbd* | *tbd* |
| **PCA (4096)** | 79.83 | 60.83 | 61.43 | 66.40 | 69.78 |

## Ablation (c) — $\lambda_{\mathrm{rsd}}$ Sweep (`BGE-M3`, `u_init=pca`)

| $\lambda_{\mathrm{rsd}}$ | STS | Ret. | Cls. | Low3 | Avg | Δ STS | Δ Ret. | Δ Cls. | Δ Avg |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.0` | 79.28 | 60.61 | 61.51 | 65.89 | 69.50 | +0.00 | +0.00 | +0.00 | +0.00 |
| `1.0` | 79.83 | 60.83 | 61.43 | 66.40 | 69.78 | +0.54 | +0.22 | -0.08 | +0.28 |
| `2.0` | 79.69 | 61.14 | 61.10 | 66.21 | 69.69 | +0.40 | +0.53 | -0.41 | +0.18 |
| `3.0` | 79.71 | 61.20 | 60.47 | 66.20 | 69.52 | +0.42 | +0.60 | -1.04 | +0.01 |
| `4.0` | 79.38 | 60.71 | 60.34 | 65.94 | 69.21 | +0.10 | +0.11 | -1.18 | -0.29 |
| `5.0` | 79.24 | 60.33 | 60.00 | 65.72 | 68.96 | -0.04 | -0.27 | -1.51 | -0.55 |

## Per-Task Gain vs. Vanilla MRL (`FlagMRL − MRL`, scale ×100)

| Task | Group | BERT Δ Low3 | BERT Δ Avg | BGE-M3 Δ Low3 | BGE-M3 Δ Avg | Qwen3 Δ Low3 | Qwen3 Δ Avg |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| STS-B | STS | +3.13 | +2.15 | -0.11 | -0.15 | +1.76 | +0.95 |
| SICK-R | STS | +1.05 | +0.30 | +0.22 | +0.11 | +1.55 | +0.85 |
| STS12 | STS | +3.42 | +2.67 | -0.84 | -0.46 | +2.54 | +1.40 |
| STS13 | STS | +3.59 | +2.18 | +2.94 | +1.44 | +2.93 | +2.09 |
| STS14 | STS | +4.07 | +2.84 | +0.96 | +0.64 | +3.78 | +2.98 |
| STS15 | STS | +1.21 | +0.98 | +0.03 | +0.15 | +0.84 | +0.82 |
| Quora (ID) | Ret | +2.69 | +1.53 | +0.82 | +0.56 | +2.19 | +0.74 |
| ArguAna | Ret | +3.09 | +1.48 | +4.26 | +0.81 | +1.44 | -0.24 |
| TREC-COVID | Ret | +0.29 | -0.17 | +12.86 | +11.26 | +3.50 | +2.35 |
| Banking77 | Cls | +2.61 | +2.05 | +1.24 | +0.91 | +2.22 | +0.48 |
| ToxicConv | Cls | +1.83 | +0.98 | -0.86 | +0.39 | +3.48 | +3.03 |
| Emotion | Cls | +5.20 | +3.09 | +9.22 | +6.66 | +1.36 | +0.91 |
| MassiveIntent | Cls | +5.05 | +2.18 | +0.20 | -0.12 | -2.80 | -3.32 |

## Resolved Checkpoints / Sources

| Table | Model / Variant | Method | Source | Note |
| --- | --- | --- | --- | --- |
| Main | bert | mrl | `_run-2026-12-19_06-48-42-MRL.log:2278` |  |
| Main | bert | ese | `_run-2026-12-19_06-48-42-MRL.log:3807` |  |
| Main | bert | mipic | `_run-2026-12-19_06-48-42-MRL.log:5321` |  |
| Main | bert | spec_mrl | `_run-2026-12-19_06-48-42-MRL.log:6824` |  |
| Main | bert | flag_mrl | `_run-2026-12-19_06-48-42-MRL.log:9842` | λ=3.0 (old log; re-run at λ=1.0 pending) |
| Main | bgem3 | mrl | `_run-2026-12-19_06-48-42-MRL.log:11328` |  |
| Main | bgem3 | ese | `_run-2026-12-19_06-48-42-MRL.log:12824` |  |
| Main | bgem3 | mipic | `_run-2026-12-19_06-48-42-MRL.log:14317` |  |
| Main | bgem3 | spec_mrl | `_run-2026-12-19_06-48-42-MRL.log:15819` |  |
| Main | bgem3 | flag_mrl | `_run-2026-12-20_03-41-24-MRL.log:4599` |  |
| Main | qwen3 | mrl | `_run-2026-12-19_06-48-42-MRL.log:20342` | fp16 (old log; bf16 re-run pending) |
| Main | qwen3 | ese | `_run-2026-12-20_03-41-24-MRL.log:3769` |  |
| Main | qwen3 | mipic | `_run-2026-12-20_03-41-24-MRL.log:10598` |  |
| Main | qwen3 | spec_mrl | `_run-2026-12-20_03-41-24-MRL.log:12072` |  |
| Main | qwen3 | flag_mrl | `_run-2026-12-20_03-41-24-MRL.log:15020` | λ=3.0 (old log; re-run at λ=1.0 pending) |
| Ablation | bgem3 | flag_mrl_full | `_run-2026-12-20_03-41-24-MRL.log:4599` |  |
| Ablation | bgem3 | comp_no_rsd | `_run-2026-12-20_03-41-24-MRL.log:2808` |  |
| Ablation | bgem3 | mrl | `_run-2026-12-19_06-48-42-MRL.log:11328` |  |
| Ablation | bgem3 | init_pca_rsd1 | `_run-2026-12-20_03-41-24-MRL.log:4599` |  |
| Ablation | bgem3 | lam_0.0 | `_run-2026-12-20_03-41-24-MRL.log:2808` |  |
| Ablation | bgem3 | lam_1.0 | `_run-2026-12-20_03-41-24-MRL.log:4599` |  |
| Ablation | bgem3 | lam_2.0 | `_run-2026-12-20_03-41-24-MRL.log:6162` |  |
| Ablation | bgem3 | lam_3.0 | `_run-2026-12-19_06-48-42-MRL.log:18860` |  |
| Ablation | bgem3 | lam_4.0 | `_run-2026-12-20_03-41-24-MRL.log:7772` |  |
| Ablation | bgem3 | lam_5.0 | `_run-2026-12-20_03-41-24-MRL.log:9752` |  |

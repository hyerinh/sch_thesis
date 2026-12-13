# Harness analysis: `gpu_hotpotqa_all`
score = `tagged:acc` · 10 models × 64 harnesses × 200 questions · varying factors: retriever, chunk_size, top_k, reranker, prompt, loop

## 1. Per-model score range across harnesses
| model          |   mean |   min |   max |   range |
|:---------------|-------:|------:|------:|--------:|
| Gemma-2-2B     |  0.452 | 0.350 | 0.515 |   0.165 |
| Gemma-2-9B     |  0.568 | 0.410 | 0.640 |   0.230 |
| Granite-3.3-2B |  0.483 | 0.360 | 0.560 |   0.200 |
| Granite-3.3-8B |  0.567 | 0.420 | 0.655 |   0.235 |
| Llama-3.1-8B   |  0.542 | 0.390 | 0.610 |   0.220 |
| Llama-3.2-3B   |  0.486 | 0.355 | 0.580 |   0.225 |
| Phi-4-mini     |  0.487 | 0.355 | 0.585 |   0.230 |
| Qwen2.5-1.5B   |  0.307 | 0.170 | 0.445 |   0.275 |
| Qwen2.5-3B     |  0.420 | 0.290 | 0.505 |   0.215 |
| Qwen2.5-7B     |  0.505 | 0.365 | 0.595 |   0.230 |

## 2. Variance decomposition (Zhang et al. 2026, Eq. 1)
| component | value | 95% CI |
|---|---|---|
| share MV (model) | 0.649 | [0.542, 0.689] |
| share HV (harness) | 0.205 | [0.142, 0.278] |
| share M×H (interaction) | 0.147 | |
| HV̄ / MV̄ | 0.44 | [0.36, 0.62] |
| partial η² (M×H) | 0.016 | F=3.27, p=7e-135 |

## 3. Pairwise reversals (paired bootstrap per harness)
| model_a        | model_b        |   mean_diff |   min_diff |   max_diff |   a_wins |   b_wins |   ties |   sig_a_wins |   sig_b_wins |   flip_rate | sig_reversal   |
|:---------------|:---------------|------------:|-----------:|-----------:|---------:|---------:|-------:|-------------:|-------------:|------------:|:---------------|
| Gemma-2-2B     | Gemma-2-9B     |      -0.116 |     -0.185 |     -0.050 |        0 |       64 |      0 |            0 |           62 |       0.000 | False          |
| Gemma-2-2B     | Granite-3.3-2B |      -0.030 |     -0.115 |      0.070 |       11 |       53 |      0 |            1 |           10 |       0.289 | True           |
| Gemma-2-2B     | Granite-3.3-8B |      -0.115 |     -0.210 |     -0.010 |        0 |       64 |      0 |            0 |           57 |       0.000 | False          |
| Gemma-2-2B     | Llama-3.1-8B   |      -0.090 |     -0.145 |     -0.010 |        0 |       64 |      0 |            0 |           52 |       0.000 | False          |
| Gemma-2-2B     | Llama-3.2-3B   |      -0.033 |     -0.110 |      0.045 |        9 |       52 |      3 |            0 |           10 |       0.232 | False          |
| Gemma-2-2B     | Phi-4-mini     |      -0.035 |     -0.130 |      0.070 |       11 |       50 |      3 |            1 |           17 |       0.273 | True           |
| Gemma-2-2B     | Qwen2.5-1.5B   |       0.145 |      0.015 |      0.275 |       64 |        0 |      0 |           55 |            0 |       0.000 | False          |
| Gemma-2-2B     | Qwen2.5-3B     |       0.032 |     -0.070 |      0.140 |       46 |       16 |      2 |           16 |            1 |       0.365 | True           |
| Gemma-2-2B     | Qwen2.5-7B     |      -0.053 |     -0.135 |      0.030 |        3 |       59 |      2 |            0 |           22 |       0.088 | False          |
| Gemma-2-9B     | Granite-3.3-2B |       0.085 |      0.000 |      0.165 |       63 |        0 |      1 |           47 |            0 |       0.000 | False          |
| Gemma-2-9B     | Granite-3.3-8B |       0.001 |     -0.075 |      0.080 |       30 |       31 |      3 |            2 |            2 |       0.461 | True           |
| Gemma-2-9B     | Llama-3.1-8B   |       0.026 |     -0.045 |      0.080 |       54 |       10 |      0 |            6 |            0 |       0.268 | False          |
| Gemma-2-9B     | Llama-3.2-3B   |       0.083 |      0.015 |      0.155 |       64 |        0 |      0 |           51 |            0 |       0.000 | False          |
| Gemma-2-9B     | Phi-4-mini     |       0.081 |      0.015 |      0.145 |       64 |        0 |      0 |           45 |            0 |       0.000 | False          |
| Gemma-2-9B     | Qwen2.5-1.5B   |       0.261 |      0.110 |      0.420 |       64 |        0 |      0 |           64 |            0 |       0.000 | False          |
| Gemma-2-9B     | Qwen2.5-3B     |       0.148 |      0.060 |      0.250 |       64 |        0 |      0 |           63 |            0 |       0.000 | False          |
| Gemma-2-9B     | Qwen2.5-7B     |       0.063 |      0.000 |      0.110 |       63 |        0 |      1 |           36 |            0 |       0.000 | False          |
| Granite-3.3-2B | Granite-3.3-8B |      -0.085 |     -0.130 |      0.010 |        1 |       63 |      0 |            0 |           50 |       0.031 | False          |
| Granite-3.3-2B | Llama-3.1-8B   |      -0.060 |     -0.125 |      0.000 |        0 |       63 |      1 |            0 |           26 |       0.000 | False          |
| Granite-3.3-2B | Llama-3.2-3B   |      -0.003 |     -0.050 |      0.065 |       27 |       33 |      4 |            0 |            0 |       0.442 | False          |
| Granite-3.3-2B | Phi-4-mini     |      -0.004 |     -0.055 |      0.040 |       24 |       34 |      6 |            0 |            0 |       0.405 | False          |
| Granite-3.3-2B | Qwen2.5-1.5B   |       0.175 |      0.025 |      0.320 |       64 |        0 |      0 |           59 |            0 |       0.000 | False          |
| Granite-3.3-2B | Qwen2.5-3B     |       0.062 |     -0.005 |      0.150 |       62 |        1 |      1 |           26 |            0 |       0.031 | False          |
| Granite-3.3-2B | Qwen2.5-7B     |      -0.022 |     -0.080 |      0.050 |       10 |       50 |      4 |            0 |            2 |       0.248 | False          |
| Granite-3.3-8B | Llama-3.1-8B   |       0.025 |     -0.065 |      0.100 |       46 |       15 |      3 |           12 |            1 |       0.342 | True           |
| Granite-3.3-8B | Llama-3.2-3B   |       0.082 |     -0.010 |      0.180 |       63 |        1 |      0 |           44 |            0 |       0.031 | False          |
| Granite-3.3-8B | Phi-4-mini     |       0.080 |      0.010 |      0.130 |       64 |        0 |      0 |           46 |            0 |       0.000 | False          |
| Granite-3.3-8B | Qwen2.5-1.5B   |       0.260 |      0.080 |      0.435 |       64 |        0 |      0 |           64 |            0 |       0.000 | False          |
| Granite-3.3-8B | Qwen2.5-3B     |       0.147 |      0.065 |      0.220 |       64 |        0 |      0 |           64 |            0 |       0.000 | False          |
| Granite-3.3-8B | Qwen2.5-7B     |       0.062 |     -0.010 |      0.115 |       62 |        2 |      0 |           31 |            0 |       0.062 | False          |
| Llama-3.1-8B   | Llama-3.2-3B   |       0.057 |     -0.005 |      0.115 |       63 |        1 |      0 |           28 |            0 |       0.031 | False          |
| Llama-3.1-8B   | Phi-4-mini     |       0.055 |     -0.005 |      0.125 |       60 |        2 |      2 |           27 |            0 |       0.060 | False          |
| Llama-3.1-8B   | Qwen2.5-1.5B   |       0.235 |      0.075 |      0.395 |       64 |        0 |      0 |           64 |            0 |       0.000 | False          |
| Llama-3.1-8B   | Qwen2.5-3B     |       0.122 |      0.025 |      0.210 |       64 |        0 |      0 |           59 |            0 |       0.000 | False          |
| Llama-3.1-8B   | Qwen2.5-7B     |       0.037 |     -0.025 |      0.090 |       56 |        3 |      5 |           17 |            0 |       0.083 | False          |
| Llama-3.2-3B   | Phi-4-mini     |      -0.002 |     -0.090 |      0.060 |       30 |       29 |      5 |            0 |            3 |       0.432 | False          |
| Llama-3.2-3B   | Qwen2.5-1.5B   |       0.178 |      0.035 |      0.330 |       64 |        0 |      0 |           59 |            0 |       0.000 | False          |
| Llama-3.2-3B   | Qwen2.5-3B     |       0.065 |     -0.005 |      0.150 |       61 |        3 |      0 |           36 |            0 |       0.091 | False          |
| Llama-3.2-3B   | Qwen2.5-7B     |      -0.020 |     -0.100 |      0.035 |       10 |       45 |      9 |            0 |            2 |       0.223 | False          |
| Phi-4-mini     | Qwen2.5-1.5B   |       0.180 |      0.025 |      0.350 |       64 |        0 |      0 |           57 |            0 |       0.000 | False          |
| Phi-4-mini     | Qwen2.5-3B     |       0.067 |      0.005 |      0.140 |       64 |        0 |      0 |           36 |            0 |       0.000 | False          |
| Phi-4-mini     | Qwen2.5-7B     |      -0.018 |     -0.065 |      0.045 |        9 |       50 |      5 |            0 |            0 |       0.223 | False          |
| Qwen2.5-1.5B   | Qwen2.5-3B     |      -0.113 |     -0.270 |      0.040 |       11 |       52 |      1 |            0 |           32 |       0.284 | False          |
| Qwen2.5-1.5B   | Qwen2.5-7B     |      -0.198 |     -0.365 |     -0.055 |        0 |       64 |      0 |            0 |           63 |       0.000 | False          |
| Qwen2.5-3B     | Qwen2.5-7B     |      -0.085 |     -0.175 |     -0.005 |        0 |       64 |      0 |            0 |           43 |       0.000 | False          |

Model pairs with a *significant* reversal: **5 / 45**. Kendall τ between harness pairs: mean 0.753, min 0.424; distinct winners: 3 (win share {'Gemma-2-2B': np.float64(0.0), 'Gemma-2-9B': np.float64(0.484), 'Granite-3.3-2B': np.float64(0.0), 'Granite-3.3-8B': np.float64(0.469), 'Llama-3.1-8B': np.float64(0.047), 'Llama-3.2-3B': np.float64(0.0), 'Phi-4-mini': np.float64(0.0), 'Qwen2.5-1.5B': np.float64(0.0), 'Qwen2.5-3B': np.float64(0.0), 'Qwen2.5-7B': np.float64(0.0)}).

## 4. Disclosure levels → comparison reliability
Admissible comparison = model A under h vs model B under h', h and h' equal on the disclosed factors. VDR = chance two admissible comparisons point opposite ways (ambiguity caused by non-disclosure, 0 at full disclosure); *_bc = bias-corrected for question-sampling noise (2·est − bootstrap mean); MCR_cond = share contradicting the verdict implied by the disclosed setting; MCR = share contradicting the harness-averaged verdict (its floor at full disclosure = generalisation failure of a fully specified comparison); GAP = range of reportable score differences.
| level                       | disclosed                                       |   VDR |   MCR_cond |   MCR |   GAP |   VDR_bc |   MCR_bc |   VDR_boot_mean |   MCR_boot_mean |
|:----------------------------|:------------------------------------------------|------:|-----------:|------:|------:|---------:|---------:|----------------:|----------------:|
| L0 model only               | -                                               | 0.246 |      0.179 | 0.179 | 0.445 |    0.226 |    0.163 |           0.266 |           0.195 |
| L1 +retriever,top_k         | retriever,top_k                                 | 0.226 |      0.169 | 0.170 | 0.328 |    0.204 |    0.153 |           0.248 |           0.187 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker             | 0.183 |      0.139 | 0.147 | 0.196 |    0.166 |    0.130 |           0.201 |           0.164 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop | 0.000 |      0.000 | 0.084 | 0.000 |    0.000 |    0.053 |           0.000 |           0.115 |

### Shapley value of disclosing each factor (VDR reduction)
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| loop       |               0.083 |             0.051 |            0.339 |
| top_k      |               0.041 |             0.016 |            0.168 |
| chunk_size |               0.041 |             0.016 |            0.165 |
| reranker   |               0.034 |             0.010 |            0.138 |
| prompt     |               0.028 |             0.011 |            0.113 |
| retriever  |               0.019 |             0.003 |            0.077 |

### Greedy disclosure order
|   step | added      |   VDR |
|-------:|:-----------|------:|
|      0 | -          | 0.246 |
|      1 | loop       | 0.195 |
|      2 | chunk_size | 0.173 |
|      3 | top_k      | 0.145 |
|      4 | reranker   | 0.108 |
|      5 | prompt     | 0.062 |
|      6 | retriever  | 0.000 |

### Noise-aware version (margin = 0.062, median 95% CI half-width of a paired model difference)
| level                       | disclosed                                       |   VDR |   MCR_cond |   MCR |   GAP |   VDR_bc |   MCR_bc |   VDR_boot_mean |   MCR_boot_mean |
|:----------------------------|:------------------------------------------------|------:|-----------:|------:|------:|---------:|---------:|----------------:|----------------:|
| L0 model only               | -                                               | 0.035 |      0.052 | 0.052 | 0.445 |    0.022 |    0.040 |           0.048 |           0.064 |
| L1 +retriever,top_k         | retriever,top_k                                 | 0.032 |      0.046 | 0.047 | 0.328 |    0.021 |    0.036 |           0.042 |           0.058 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker             | 0.017 |      0.029 | 0.032 | 0.196 |    0.012 |    0.023 |           0.022 |           0.041 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop | 0.000 |      0.000 | 0.002 | 0.000 |    0.000 |    0.000 |           0.000 |           0.010 |

### Shapley value, noise-aware
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| loop       |               0.018 |             0.020 |            0.510 |
| chunk_size |               0.005 |             0.007 |            0.150 |
| reranker   |               0.004 |             0.005 |            0.122 |
| top_k      |               0.004 |             0.003 |            0.111 |
| prompt     |               0.003 |             0.004 |            0.074 |
| retriever  |               0.001 |             0.001 |            0.032 |

## 5. Factor ANOVA on cell means (type II)
|                        |   sum_sq |   df |       F |       PR(>F) |   share_SS |
|:-----------------------|---------:|-----:|--------:|-------------:|-----------:|
| C(model)               | 3.466    |    9 | 647.1   |   1.489e-292 |   0.6485   |
| C(model):C(prompt)     | 0.5311   |    9 |  99.16  |   1.467e-110 |   0.09937  |
| C(loop)                | 0.4903   |    1 | 823.9   |   8.996e-113 |   0.09174  |
| Residual               | 0.3392   |  570 | nan     | nan          |   0.06347  |
| C(chunk_size)          | 0.1906   |    1 | 320.3   |   3.575e-57  |   0.03566  |
| C(reranker)            | 0.1133   |    1 | 190.4   |   1.434e-37  |   0.0212   |
| C(top_k)               | 0.0947   |    1 | 159.1   |   2.391e-32  |   0.01772  |
| C(model):C(loop)       | 0.05722  |    9 |  10.68  |   2.163e-15  |   0.01071  |
| C(retriever)           | 0.02711  |    1 |  45.54  |   3.678e-11  |   0.005071 |
| C(model):C(reranker)   | 0.01027  |    9 |   1.917 |   0.0471     |   0.001922 |
| C(model):C(top_k)      | 0.009644 |    9 |   1.8   |   0.06531    |   0.001804 |
| C(model):C(chunk_size) | 0.007194 |    9 |   1.343 |   0.2113     |   0.001346 |
| C(model):C(retriever)  | 0.006664 |    9 |   1.244 |   0.2651     |   0.001247 |
| C(prompt)              | 0.001224 |    1 |   2.056 |   0.1521     |   0.000229 |

## 6. Harness distance vs. instability
|   distance |   n_pairs |   mean_abs_score_change |   pair_flip_prob |
|-----------:|----------:|------------------------:|-----------------:|
|      1.000 |   192.000 |                   0.038 |            0.088 |
|      2.000 |   480.000 |                   0.051 |            0.102 |
|      3.000 |   640.000 |                   0.060 |            0.113 |
|      4.000 |   480.000 |                   0.069 |            0.120 |
|      5.000 |   192.000 |                   0.076 |            0.127 |
|      6.000 |    32.000 |                   0.082 |            0.127 |

## 7. Evaluation-layer choice (parser × metric)
| model          |   strict:em |   strict:f1 |   strict:acc |   tagged:em |   tagged:f1 |   tagged:acc |
|:---------------|------------:|------------:|-------------:|------------:|------------:|-------------:|
| Gemma-2-2B     |       0.200 |       0.310 |        0.537 |       0.388 |       0.514 |        0.452 |
| Gemma-2-9B     |       0.260 |       0.384 |        0.621 |       0.515 |       0.635 |        0.568 |
| Granite-3.3-2B |       0.151 |       0.276 |        0.547 |       0.285 |       0.437 |        0.483 |
| Granite-3.3-8B |       0.163 |       0.310 |        0.616 |       0.343 |       0.513 |        0.568 |
| Llama-3.1-8B   |       0.201 |       0.296 |        0.620 |       0.425 |       0.552 |        0.542 |
| Llama-3.2-3B   |       0.191 |       0.282 |        0.561 |       0.395 |       0.519 |        0.486 |
| Phi-4-mini     |       0.153 |       0.307 |        0.533 |       0.301 |       0.452 |        0.487 |
| Qwen2.5-1.5B   |       0.164 |       0.238 |        0.429 |       0.203 |       0.304 |        0.307 |
| Qwen2.5-3B     |       0.175 |       0.258 |        0.470 |       0.357 |       0.470 |        0.420 |
| Qwen2.5-7B     |       0.227 |       0.319 |        0.563 |       0.459 |       0.579 |        0.505 |

| score_a    | score_b    |   kendall_tau |
|:-----------|:-----------|--------------:|
| strict:em  | strict:f1  |         0.467 |
| strict:em  | strict:acc |         0.422 |
| strict:em  | tagged:em  |         0.822 |
| strict:em  | tagged:f1  |         0.778 |
| strict:em  | tagged:acc |         0.333 |
| strict:f1  | strict:acc |         0.600 |
| strict:f1  | tagged:em  |         0.556 |
| strict:f1  | tagged:f1  |         0.600 |
| strict:f1  | tagged:acc |         0.689 |
| strict:acc | tagged:em  |         0.600 |
| strict:acc | tagged:f1  |         0.644 |
| strict:acc | tagged:acc |         0.822 |
| tagged:em  | tagged:f1  |         0.956 |
| tagged:em  | tagged:acc |         0.511 |
| tagged:f1  | tagged:acc |         0.556 |

## 8. Retrieval diagnostics (gold-title recall of shown context)
| retriever   |   chunk_size | reranker      |   top_k |   gold_recall |   n_ctx_words |
|:------------|-------------:|:--------------|--------:|--------------:|--------------:|
| bm25        |           32 | cross-encoder |       3 |         0.792 |       106.910 |
| bm25        |           32 | cross-encoder |      10 |         0.883 |       358.701 |
| bm25        |           32 | none          |       3 |         0.683 |       108.558 |
| bm25        |           32 | none          |      10 |         0.838 |       367.157 |
| bm25        |          128 | cross-encoder |       3 |         0.823 |       261.817 |
| bm25        |          128 | cross-encoder |      10 |         0.894 |       995.663 |
| bm25        |          128 | none          |       3 |         0.695 |       276.092 |
| bm25        |          128 | none          |      10 |         0.859 |      1024.005 |
| dense       |           32 | cross-encoder |       3 |         0.789 |       106.687 |
| dense       |           32 | cross-encoder |      10 |         0.883 |       350.779 |
| dense       |           32 | none          |       3 |         0.759 |       101.591 |
| dense       |           32 | none          |      10 |         0.855 |       339.863 |
| dense       |          128 | cross-encoder |       3 |         0.820 |       265.750 |
| dense       |          128 | cross-encoder |      10 |         0.907 |       989.926 |
| dense       |          128 | none          |       3 |         0.796 |       268.409 |
| dense       |          128 | none          |      10 |         0.882 |      1012.069 |

## 9. Evaluation layer as harness factors (parser × metric added)
10 models × 384 harnesses (run × parser × metric). share MV 0.088, HV 0.841, M×H 0.071; HV̄/MV̄ 5.75; significant-reversal pairs 29/45; Kendall τ mean 0.432; distinct winners 5.

| model_a        | model_b        |   mean_diff |   min_diff |   max_diff |   a_wins |   b_wins |   sig_a_wins |   sig_b_wins |   flip_rate | sig_reversal   |
|:---------------|:---------------|------------:|-----------:|-----------:|---------:|---------:|-------------:|-------------:|------------:|:---------------|
| Gemma-2-2B     | Gemma-2-9B     |      -0.097 |     -0.190 |      0.004 |        3 |      351 |            0 |          337 |       0.014 | False          |
| Gemma-2-2B     | Granite-3.3-2B |       0.037 |     -0.115 |      0.210 |      233 |      118 |          160 |           33 |       0.374 | True           |
| Gemma-2-2B     | Granite-3.3-8B |      -0.018 |     -0.210 |      0.135 |      142 |      206 |           46 |          134 |       0.398 | True           |
| Gemma-2-2B     | Llama-3.1-8B   |      -0.039 |     -0.190 |      0.093 |       74 |      272 |           34 |          140 |       0.274 | True           |
| Gemma-2-2B     | Llama-3.2-3B   |      -0.005 |     -0.130 |      0.095 |      144 |      201 |           52 |           27 |       0.394 | True           |
| Gemma-2-2B     | Phi-4-mini     |       0.028 |     -0.139 |      0.145 |      234 |      112 |          137 |           49 |       0.356 | True           |
| Gemma-2-2B     | Qwen2.5-1.5B   |       0.126 |      0.000 |      0.423 |      352 |        0 |          299 |            0 |       0.000 | False          |
| Gemma-2-2B     | Qwen2.5-3B     |       0.042 |     -0.075 |      0.140 |      309 |       40 |          141 |            2 |       0.168 | True           |
| Gemma-2-2B     | Qwen2.5-7B     |      -0.042 |     -0.150 |      0.078 |       51 |      294 |           32 |          125 |       0.204 | True           |
| Gemma-2-9B     | Granite-3.3-2B |       0.134 |     -0.045 |      0.380 |      348 |        6 |          295 |            0 |       0.028 | False          |
| Gemma-2-9B     | Granite-3.3-8B |       0.078 |     -0.085 |      0.280 |      267 |       82 |          201 |           13 |       0.298 | True           |
| Gemma-2-9B     | Llama-3.1-8B   |       0.058 |     -0.130 |      0.222 |      317 |       37 |          217 |            9 |       0.160 | True           |
| Gemma-2-9B     | Llama-3.2-3B   |       0.091 |     -0.060 |      0.224 |      348 |        6 |          305 |            0 |       0.028 | False          |
| Gemma-2-9B     | Phi-4-mini     |       0.125 |     -0.136 |      0.275 |      327 |       30 |          294 |           25 |       0.133 | True           |
| Gemma-2-9B     | Qwen2.5-1.5B   |       0.223 |      0.000 |      0.554 |      355 |        0 |          352 |            0 |       0.000 | False          |
| Gemma-2-9B     | Qwen2.5-3B     |       0.139 |      0.000 |      0.250 |      355 |        0 |          348 |            0 |       0.000 | False          |
| Gemma-2-9B     | Qwen2.5-7B     |       0.055 |     -0.060 |      0.207 |      350 |        3 |          222 |            0 |       0.014 | False          |
| Granite-3.3-2B | Granite-3.3-8B |      -0.056 |     -0.195 |      0.035 |       23 |      326 |            0 |          191 |       0.102 | False          |
| Granite-3.3-2B | Llama-3.1-8B   |      -0.076 |     -0.315 |      0.059 |       32 |      318 |           32 |          230 |       0.138 | True           |
| Granite-3.3-2B | Llama-3.2-3B   |      -0.043 |     -0.235 |      0.065 |       78 |      258 |           32 |          125 |       0.274 | True           |
| Granite-3.3-2B | Phi-4-mini     |      -0.009 |     -0.153 |      0.120 |      147 |      193 |            4 |           48 |       0.386 | True           |
| Granite-3.3-2B | Qwen2.5-1.5B   |       0.089 |     -0.135 |      0.332 |      276 |       70 |          218 |           12 |       0.263 | True           |
| Granite-3.3-2B | Qwen2.5-3B     |       0.005 |     -0.175 |      0.150 |      199 |      151 |          100 |           65 |       0.409 | True           |
| Granite-3.3-2B | Qwen2.5-7B     |      -0.079 |     -0.285 |      0.050 |       58 |      287 |           32 |          196 |       0.226 | True           |
| Granite-3.3-8B | Llama-3.1-8B   |      -0.021 |     -0.190 |      0.102 |      120 |      225 |           47 |           94 |       0.367 | True           |
| Granite-3.3-8B | Llama-3.2-3B   |       0.013 |     -0.155 |      0.180 |      207 |      144 |          104 |           44 |       0.405 | True           |
| Granite-3.3-8B | Phi-4-mini     |       0.047 |     -0.126 |      0.145 |      298 |       54 |          160 |           20 |       0.219 | True           |
| Granite-3.3-8B | Qwen2.5-1.5B   |       0.145 |     -0.055 |      0.446 |      312 |       36 |          249 |            0 |       0.153 | False          |
| Granite-3.3-8B | Qwen2.5-3B     |       0.060 |     -0.095 |      0.225 |      279 |       69 |          183 |           10 |       0.262 | True           |
| Granite-3.3-8B | Qwen2.5-7B     |      -0.023 |     -0.200 |      0.115 |      155 |      197 |           99 |          147 |       0.415 | True           |
| Llama-3.1-8B   | Llama-3.2-3B   |       0.034 |     -0.040 |      0.115 |      327 |       23 |           85 |            0 |       0.102 | False          |
| Llama-3.1-8B   | Phi-4-mini     |       0.067 |     -0.208 |      0.245 |      316 |       37 |          258 |           32 |       0.159 | True           |
| Llama-3.1-8B   | Qwen2.5-1.5B   |       0.165 |      0.000 |      0.477 |      352 |        0 |          322 |            0 |       0.000 | False          |
| Llama-3.1-8B   | Qwen2.5-3B     |       0.081 |     -0.018 |      0.265 |      320 |       32 |          239 |           24 |       0.139 | True           |
| Llama-3.1-8B   | Qwen2.5-7B     |      -0.003 |     -0.100 |      0.130 |      141 |      203 |           52 |           74 |       0.389 | True           |
| Llama-3.2-3B   | Phi-4-mini     |       0.033 |     -0.208 |      0.160 |      269 |       78 |          157 |           35 |       0.285 | True           |
| Llama-3.2-3B   | Qwen2.5-1.5B   |       0.132 |     -0.015 |      0.450 |      348 |        2 |          300 |            0 |       0.009 | False          |
| Llama-3.2-3B   | Qwen2.5-3B     |       0.047 |     -0.040 |      0.175 |      301 |       47 |          144 |           26 |       0.192 | True           |
| Llama-3.2-3B   | Qwen2.5-7B     |      -0.037 |     -0.127 |      0.060 |       40 |      298 |            1 |          129 |       0.162 | True           |
| Phi-4-mini     | Qwen2.5-1.5B   |       0.098 |     -0.065 |      0.350 |      267 |       82 |          208 |            0 |       0.298 | False          |
| Phi-4-mini     | Qwen2.5-3B     |       0.014 |     -0.125 |      0.207 |      190 |      162 |          106 |           35 |       0.419 | True           |
| Phi-4-mini     | Qwen2.5-7B     |      -0.070 |     -0.235 |      0.192 |       50 |      299 |           32 |          201 |       0.203 | True           |
| Qwen2.5-1.5B   | Qwen2.5-3B     |      -0.084 |     -0.375 |      0.040 |       50 |      298 |            0 |          147 |       0.203 | False          |
| Qwen2.5-1.5B   | Qwen2.5-7B     |      -0.168 |     -0.514 |      0.000 |        0 |      352 |            0 |          350 |       0.000 | False          |
| Qwen2.5-3B     | Qwen2.5-7B     |      -0.084 |     -0.186 |      0.005 |        4 |      347 |            0 |          299 |       0.019 | False          |

### Disclosure levels
| level                       | disclosed                                                     |   VDR |   MCR_cond |   MCR |   GAP |   VDR_bc |   MCR_bc |
|:----------------------------|:--------------------------------------------------------------|------:|-----------:|------:|------:|---------:|---------:|
| L0 model only               | -                                                             | 0.432 |      0.349 | 0.349 | 1.402 |    0.432 |    0.348 |
| L1 +retriever,top_k         | retriever,top_k                                               | 0.431 |      0.348 | 0.348 | 1.361 |    0.431 |    0.347 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker                           | 0.427 |      0.343 | 0.344 | 1.298 |    0.428 |    0.343 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop               | 0.376 |      0.310 | 0.318 | 0.761 |    0.381 |    0.315 |
| L4 +parser,metric           | retriever,top_k,chunk_size,reranker,prompt,loop,parser,metric | 0.000 |      0.000 | 0.158 | 0.000 |    0.000 |    0.143 |
| E1 metric                   | metric                                                        | 0.364 |      0.278 | 0.302 | 0.897 |    0.358 |    0.297 |
| E2 parser,metric            | parser,metric                                                 | 0.294 |      0.239 | 0.271 | 0.648 |    0.283 |    0.265 |
| E3 +prompt                  | parser,metric,prompt                                          | 0.195 |      0.141 | 0.211 | 0.309 |    0.181 |    0.202 |

### Noise-aware (margin 0.059)
| level                       | disclosed                                                     |   VDR |   MCR_cond |   MCR |   GAP |
|:----------------------------|:--------------------------------------------------------------|------:|-----------:|------:|------:|
| L0 model only               | -                                                             | 0.263 |      0.260 | 0.260 | 1.402 |
| L1 +retriever,top_k         | retriever,top_k                                               | 0.260 |      0.258 | 0.258 | 1.361 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker                           | 0.255 |      0.252 | 0.254 | 1.298 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop               | 0.197 |      0.211 | 0.217 | 0.761 |
| L4 +parser,metric           | retriever,top_k,chunk_size,reranker,prompt,loop,parser,metric | 0.000 |      0.000 | 0.037 | 0.000 |
| E1 metric                   | metric                                                        | 0.185 |      0.185 | 0.202 | 0.897 |
| E2 parser,metric            | parser,metric                                                 | 0.118 |      0.140 | 0.161 | 0.648 |
| E3 +prompt                  | parser,metric,prompt                                          | 0.026 |      0.037 | 0.074 | 0.309 |

### Shapley (VDR reduction)
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| metric     |               0.156 |             0.068 |            0.361 |
| prompt     |               0.087 |             0.027 |            0.202 |
| parser     |               0.080 |             0.033 |            0.186 |
| loop       |               0.037 |             0.005 |            0.085 |
| top_k      |               0.022 |             0.001 |            0.051 |
| chunk_size |               0.021 |             0.001 |            0.048 |
| reranker   |               0.018 |             0.001 |            0.042 |
| retriever  |               0.010 |             0.000 |            0.024 |

### Shapley, noise-aware
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| metric     |               0.104 |             0.077 |            0.397 |
| prompt     |               0.070 |             0.042 |            0.268 |
| parser     |               0.066 |             0.039 |            0.253 |
| loop       |               0.011 |             0.008 |            0.042 |
| top_k      |               0.003 |             0.002 |            0.013 |
| chunk_size |               0.003 |             0.002 |            0.013 |
| reranker   |               0.003 |             0.002 |            0.011 |
| retriever  |               0.001 |             0.001 |            0.004 |

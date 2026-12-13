# Harness analysis: `gpu_hotpotqa`
score = `tagged:acc` · 6 models × 64 harnesses × 200 questions · varying factors: retriever, chunk_size, top_k, reranker, prompt, loop

## 1. Per-model score range across harnesses
| model          |   mean |   min |   max |   range |
|:---------------|-------:|------:|------:|--------:|
| Gemma-2-2B     |  0.452 | 0.350 | 0.515 |   0.165 |
| Granite-3.3-2B |  0.483 | 0.360 | 0.560 |   0.200 |
| Llama-3.2-3B   |  0.486 | 0.355 | 0.580 |   0.225 |
| Phi-4-mini     |  0.487 | 0.355 | 0.585 |   0.230 |
| Qwen2.5-1.5B   |  0.307 | 0.170 | 0.445 |   0.275 |
| Qwen2.5-3B     |  0.420 | 0.290 | 0.505 |   0.215 |

## 2. Variance decomposition (Zhang et al. 2026, Eq. 1)
| component | value | 95% CI |
|---|---|---|
| share MV (model) | 0.571 | [0.447, 0.616] |
| share HV (harness) | 0.200 | [0.143, 0.286] |
| share M×H (interaction) | 0.228 | |
| HV̄ / MV̄ | 0.54 | [0.46, 0.74] |
| partial η² (M×H) | 0.021 | F=4.35, p=1.8e-129 |

## 3. Pairwise reversals (paired bootstrap per harness)
| model_a        | model_b        |   mean_diff |   min_diff |   max_diff |   a_wins |   b_wins |   ties |   sig_a_wins |   sig_b_wins |   flip_rate | sig_reversal   |
|:---------------|:---------------|------------:|-----------:|-----------:|---------:|---------:|-------:|-------------:|-------------:|------------:|:---------------|
| Gemma-2-2B     | Granite-3.3-2B |      -0.030 |     -0.115 |      0.070 |       11 |       53 |      0 |            1 |           10 |       0.289 | True           |
| Gemma-2-2B     | Llama-3.2-3B   |      -0.033 |     -0.110 |      0.045 |        9 |       52 |      3 |            0 |           10 |       0.232 | False          |
| Gemma-2-2B     | Phi-4-mini     |      -0.035 |     -0.130 |      0.070 |       11 |       50 |      3 |            1 |           17 |       0.273 | True           |
| Gemma-2-2B     | Qwen2.5-1.5B   |       0.145 |      0.015 |      0.275 |       64 |        0 |      0 |           55 |            0 |       0.000 | False          |
| Gemma-2-2B     | Qwen2.5-3B     |       0.032 |     -0.070 |      0.140 |       46 |       16 |      2 |           16 |            1 |       0.365 | True           |
| Granite-3.3-2B | Llama-3.2-3B   |      -0.003 |     -0.050 |      0.065 |       27 |       33 |      4 |            0 |            0 |       0.442 | False          |
| Granite-3.3-2B | Phi-4-mini     |      -0.004 |     -0.055 |      0.040 |       24 |       34 |      6 |            0 |            0 |       0.405 | False          |
| Granite-3.3-2B | Qwen2.5-1.5B   |       0.175 |      0.025 |      0.320 |       64 |        0 |      0 |           59 |            0 |       0.000 | False          |
| Granite-3.3-2B | Qwen2.5-3B     |       0.062 |     -0.005 |      0.150 |       62 |        1 |      1 |           26 |            0 |       0.031 | False          |
| Llama-3.2-3B   | Phi-4-mini     |      -0.002 |     -0.090 |      0.060 |       30 |       29 |      5 |            0 |            3 |       0.432 | False          |
| Llama-3.2-3B   | Qwen2.5-1.5B   |       0.178 |      0.035 |      0.330 |       64 |        0 |      0 |           59 |            0 |       0.000 | False          |
| Llama-3.2-3B   | Qwen2.5-3B     |       0.065 |     -0.005 |      0.150 |       61 |        3 |      0 |           36 |            0 |       0.091 | False          |
| Phi-4-mini     | Qwen2.5-1.5B   |       0.180 |      0.025 |      0.350 |       64 |        0 |      0 |           57 |            0 |       0.000 | False          |
| Phi-4-mini     | Qwen2.5-3B     |       0.067 |      0.005 |      0.140 |       64 |        0 |      0 |           36 |            0 |       0.000 | False          |
| Qwen2.5-1.5B   | Qwen2.5-3B     |      -0.113 |     -0.270 |      0.040 |       11 |       52 |      1 |            0 |           32 |       0.284 | False          |

Model pairs with a *significant* reversal: **3 / 15**. Kendall τ between harness pairs: mean 0.585, min -0.067; distinct winners: 4 (win share {'Gemma-2-2B': np.float64(0.125), 'Granite-3.3-2B': np.float64(0.297), 'Llama-3.2-3B': np.float64(0.281), 'Phi-4-mini': np.float64(0.297), 'Qwen2.5-1.5B': np.float64(0.0), 'Qwen2.5-3B': np.float64(0.0)}).

## 4. Disclosure levels → comparison reliability
Admissible comparison = model A under h vs model B under h', h and h' equal on the disclosed factors. VDR = chance two admissible comparisons point opposite ways (ambiguity caused by non-disclosure, 0 at full disclosure); *_bc = bias-corrected for question-sampling noise (2·est − bootstrap mean); MCR_cond = share contradicting the verdict implied by the disclosed setting; MCR = share contradicting the harness-averaged verdict (its floor at full disclosure = generalisation failure of a fully specified comparison); GAP = range of reportable score differences.
| level                       | disclosed                                       |   VDR |   MCR_cond |   MCR |   GAP |   VDR_bc |   MCR_bc |   VDR_boot_mean |   MCR_boot_mean |
|:----------------------------|:------------------------------------------------|------:|-----------:|------:|------:|---------:|---------:|----------------:|----------------:|
| L0 model only               | -                                               | 0.280 |      0.214 | 0.214 | 0.437 |    0.259 |    0.201 |           0.300 |           0.228 |
| L1 +retriever,top_k         | retriever,top_k                                 | 0.258 |      0.207 | 0.207 | 0.325 |    0.235 |    0.193 |           0.281 |           0.221 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker             | 0.199 |      0.161 | 0.180 | 0.196 |    0.175 |    0.163 |           0.223 |           0.197 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop | 0.000 |      0.000 | 0.149 | 0.000 |    0.000 |    0.129 |           0.000 |           0.169 |

### Shapley value of disclosing each factor (VDR reduction)
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| loop       |               0.066 |             0.030 |            0.235 |
| chunk_size |               0.055 |             0.020 |            0.197 |
| top_k      |               0.049 |             0.017 |            0.176 |
| reranker   |               0.043 |             0.011 |            0.155 |
| prompt     |               0.041 |             0.017 |            0.148 |
| retriever  |               0.025 |             0.002 |            0.090 |

### Greedy disclosure order
|   step | added      |   VDR |
|-------:|:-----------|------:|
|      0 | -          | 0.280 |
|      1 | loop       | 0.250 |
|      2 | chunk_size | 0.224 |
|      3 | top_k      | 0.197 |
|      4 | reranker   | 0.159 |
|      5 | prompt     | 0.092 |
|      6 | retriever  | 0.000 |

### Noise-aware version (margin = 0.065, median 95% CI half-width of a paired model difference)
| level                       | disclosed                                       |   VDR |   MCR_cond |   MCR |   GAP |   VDR_bc |   MCR_bc |   VDR_boot_mean |   MCR_boot_mean |
|:----------------------------|:------------------------------------------------|------:|-----------:|------:|------:|---------:|---------:|----------------:|----------------:|
| L0 model only               | -                                               | 0.028 |      0.054 | 0.054 | 0.437 |    0.014 |    0.042 |           0.043 |           0.067 |
| L1 +retriever,top_k         | retriever,top_k                                 | 0.025 |      0.047 | 0.048 | 0.325 |    0.014 |    0.035 |           0.037 |           0.061 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker             | 0.013 |      0.027 | 0.031 | 0.196 |    0.009 |    0.023 |           0.016 |           0.040 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop | 0.000 |      0.000 | 0.004 | 0.000 |    0.000 |    0.000 |           0.000 |           0.016 |

### Shapley value, noise-aware
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| loop       |               0.012 |             0.013 |            0.419 |
| chunk_size |               0.005 |             0.007 |            0.183 |
| prompt     |               0.004 |             0.007 |            0.131 |
| reranker   |               0.004 |             0.004 |            0.123 |
| top_k      |               0.003 |             0.002 |            0.119 |
| retriever  |               0.001 |             0.001 |            0.025 |

## 5. Factor ANOVA on cell means (type II)
|                        |   sum_sq |   df |       F |       PR(>F) |   share_SS |
|:-----------------------|---------:|-----:|--------:|-------------:|-----------:|
| C(model)               | 1.553    |    5 | 605.1   |   2.056e-167 |  0.5713    |
| C(model):C(prompt)     | 0.483    |    5 | 188.2   |   6.859e-96  |  0.1777    |
| C(loop)                | 0.1879   |    1 | 366.1   |   5.317e-56  |  0.06913   |
| Residual               | 0.1755   |  342 | nan     | nan          |  0.06458   |
| C(chunk_size)          | 0.1192   |    1 | 232.2   |   2.234e-40  |  0.04384   |
| C(reranker)            | 0.06628  |    1 | 129.1   |   1.329e-25  |  0.02438   |
| C(top_k)               | 0.05262  |    1 | 102.5   |   3.017e-21  |  0.01936   |
| C(model):C(loop)       | 0.02673  |    5 |  10.41  |   2.585e-09  |  0.009832  |
| C(prompt)              | 0.0174   |    1 |  33.9   |   1.336e-08  |  0.006402  |
| C(retriever)           | 0.01336  |    1 |  26.03  |   5.589e-07  |  0.004915  |
| C(model):C(top_k)      | 0.008254 |    5 |   3.216 |   0.007491   |  0.003037  |
| C(model):C(reranker)   | 0.006284 |    5 |   2.449 |   0.03369    |  0.002312  |
| C(model):C(chunk_size) | 0.00616  |    5 |   2.4   |   0.03695    |  0.002266  |
| C(model):C(retriever)  | 0.002651 |    5 |   1.033 |   0.3981     |  0.0009751 |

## 6. Harness distance vs. instability
|   distance |   n_pairs |   mean_abs_score_change |   pair_flip_prob |
|-----------:|----------:|------------------------:|-----------------:|
|      1.000 |   192.000 |                   0.037 |            0.150 |
|      2.000 |   480.000 |                   0.050 |            0.174 |
|      3.000 |   640.000 |                   0.060 |            0.192 |
|      4.000 |   480.000 |                   0.069 |            0.204 |
|      5.000 |   192.000 |                   0.077 |            0.221 |
|      6.000 |    32.000 |                   0.084 |            0.217 |

## 7. Evaluation-layer choice (parser × metric)
| model          |   strict:em |   strict:f1 |   strict:acc |   tagged:em |   tagged:f1 |   tagged:acc |
|:---------------|------------:|------------:|-------------:|------------:|------------:|-------------:|
| Gemma-2-2B     |       0.200 |       0.310 |        0.537 |       0.388 |       0.514 |        0.452 |
| Granite-3.3-2B |       0.151 |       0.276 |        0.547 |       0.285 |       0.437 |        0.483 |
| Llama-3.2-3B   |       0.191 |       0.282 |        0.561 |       0.395 |       0.519 |        0.486 |
| Phi-4-mini     |       0.153 |       0.307 |        0.533 |       0.301 |       0.452 |        0.487 |
| Qwen2.5-1.5B   |       0.164 |       0.238 |        0.429 |       0.203 |       0.304 |        0.307 |
| Qwen2.5-3B     |       0.175 |       0.258 |        0.470 |       0.357 |       0.470 |        0.420 |

| score_a    | score_b    |   kendall_tau |
|:-----------|:-----------|--------------:|
| strict:em  | strict:f1  |         0.333 |
| strict:em  | strict:acc |         0.067 |
| strict:em  | tagged:em  |         0.600 |
| strict:em  | tagged:f1  |         0.600 |
| strict:em  | tagged:acc |        -0.067 |
| strict:f1  | strict:acc |         0.467 |
| strict:f1  | tagged:em  |         0.467 |
| strict:f1  | tagged:f1  |         0.467 |
| strict:f1  | tagged:acc |         0.600 |
| strict:acc | tagged:em  |         0.467 |
| strict:acc | tagged:f1  |         0.467 |
| strict:acc | tagged:acc |         0.600 |
| tagged:em  | tagged:f1  |         1.000 |
| tagged:em  | tagged:acc |         0.333 |
| tagged:f1  | tagged:acc |         0.333 |

## 8. Retrieval diagnostics (gold-title recall of shown context)
| retriever   |   chunk_size | reranker      |   top_k |   gold_recall |   n_ctx_words |
|:------------|-------------:|:--------------|--------:|--------------:|--------------:|
| bm25        |           32 | cross-encoder |       3 |         0.782 |       105.483 |
| bm25        |           32 | cross-encoder |      10 |         0.877 |       354.370 |
| bm25        |           32 | none          |       3 |         0.670 |       107.125 |
| bm25        |           32 | none          |      10 |         0.831 |       361.701 |
| bm25        |          128 | cross-encoder |       3 |         0.815 |       258.324 |
| bm25        |          128 | cross-encoder |      10 |         0.888 |       981.758 |
| bm25        |          128 | none          |       3 |         0.683 |       272.083 |
| bm25        |          128 | none          |      10 |         0.852 |      1011.049 |
| dense       |           32 | cross-encoder |       3 |         0.778 |       105.145 |
| dense       |           32 | cross-encoder |      10 |         0.876 |       346.867 |
| dense       |           32 | none          |       3 |         0.750 |       100.273 |
| dense       |           32 | none          |      10 |         0.847 |       336.296 |
| dense       |          128 | cross-encoder |       3 |         0.811 |       262.525 |
| dense       |          128 | cross-encoder |      10 |         0.902 |       979.139 |
| dense       |          128 | none          |       3 |         0.788 |       265.380 |
| dense       |          128 | none          |      10 |         0.875 |      1002.147 |

## 9. Evaluation layer as harness factors (parser × metric added)
6 models × 384 harnesses (run × parser × metric). share MV 0.059, HV 0.859, M×H 0.082; HV̄/MV̄ 6.67; significant-reversal pairs 11/15; Kendall τ mean 0.285; distinct winners 5.

| model_a        | model_b        |   mean_diff |   min_diff |   max_diff |   a_wins |   b_wins |   sig_a_wins |   sig_b_wins |   flip_rate | sig_reversal   |
|:---------------|:---------------|------------:|-----------:|-----------:|---------:|---------:|-------------:|-------------:|------------:|:---------------|
| Gemma-2-2B     | Granite-3.3-2B |       0.037 |     -0.115 |      0.210 |      233 |      118 |          160 |           33 |       0.374 | True           |
| Gemma-2-2B     | Llama-3.2-3B   |      -0.005 |     -0.130 |      0.095 |      144 |      201 |           52 |           27 |       0.394 | True           |
| Gemma-2-2B     | Phi-4-mini     |       0.028 |     -0.139 |      0.145 |      234 |      112 |          137 |           49 |       0.356 | True           |
| Gemma-2-2B     | Qwen2.5-1.5B   |       0.126 |      0.000 |      0.423 |      352 |        0 |          299 |            0 |       0.000 | False          |
| Gemma-2-2B     | Qwen2.5-3B     |       0.042 |     -0.075 |      0.140 |      309 |       40 |          141 |            2 |       0.168 | True           |
| Granite-3.3-2B | Llama-3.2-3B   |      -0.043 |     -0.235 |      0.065 |       78 |      258 |           32 |          125 |       0.274 | True           |
| Granite-3.3-2B | Phi-4-mini     |      -0.009 |     -0.153 |      0.120 |      147 |      193 |            4 |           48 |       0.386 | True           |
| Granite-3.3-2B | Qwen2.5-1.5B   |       0.089 |     -0.135 |      0.332 |      276 |       70 |          218 |           12 |       0.263 | True           |
| Granite-3.3-2B | Qwen2.5-3B     |       0.005 |     -0.175 |      0.150 |      199 |      151 |          100 |           65 |       0.409 | True           |
| Llama-3.2-3B   | Phi-4-mini     |       0.033 |     -0.208 |      0.160 |      269 |       78 |          157 |           35 |       0.285 | True           |
| Llama-3.2-3B   | Qwen2.5-1.5B   |       0.132 |     -0.015 |      0.450 |      348 |        2 |          300 |            0 |       0.009 | False          |
| Llama-3.2-3B   | Qwen2.5-3B     |       0.047 |     -0.040 |      0.175 |      301 |       47 |          144 |           26 |       0.192 | True           |
| Phi-4-mini     | Qwen2.5-1.5B   |       0.098 |     -0.065 |      0.350 |      267 |       82 |          208 |            0 |       0.298 | False          |
| Phi-4-mini     | Qwen2.5-3B     |       0.014 |     -0.125 |      0.207 |      190 |      162 |          106 |           35 |       0.419 | True           |
| Qwen2.5-1.5B   | Qwen2.5-3B     |      -0.084 |     -0.375 |      0.040 |       50 |      298 |            0 |          147 |       0.203 | False          |

### Disclosure levels
| level                       | disclosed                                                     |   VDR |   MCR_cond |   MCR |   GAP |   VDR_bc |   MCR_bc |
|:----------------------------|:--------------------------------------------------------------|------:|-----------:|------:|------:|---------:|---------:|
| L0 model only               | -                                                             | 0.456 |      0.386 | 0.386 | 1.332 |    0.456 |    0.387 |
| L1 +retriever,top_k         | retriever,top_k                                               | 0.455 |      0.385 | 0.386 | 1.283 |    0.456 |    0.386 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker                           | 0.452 |      0.381 | 0.383 | 1.215 |    0.454 |    0.383 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop               | 0.415 |      0.349 | 0.367 | 0.719 |    0.423 |    0.366 |
| L4 +parser,metric           | retriever,top_k,chunk_size,reranker,prompt,loop,parser,metric | 0.000 |      0.000 | 0.222 | 0.000 |    0.000 |    0.214 |
| E1 metric                   | metric                                                        | 0.387 |      0.311 | 0.344 | 0.839 |    0.380 |    0.342 |
| E2 parser,metric            | parser,metric                                                 | 0.323 |      0.267 | 0.314 | 0.619 |    0.310 |    0.312 |
| E3 +prompt                  | parser,metric,prompt                                          | 0.222 |      0.169 | 0.260 | 0.284 |    0.207 |    0.254 |

### Noise-aware (margin 0.060)
| level                       | disclosed                                                     |   VDR |   MCR_cond |   MCR |   GAP |
|:----------------------------|:--------------------------------------------------------------|------:|-----------:|------:|------:|
| L0 model only               | -                                                             | 0.256 |      0.278 | 0.278 | 1.332 |
| L1 +retriever,top_k         | retriever,top_k                                               | 0.254 |      0.275 | 0.276 | 1.283 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker                           | 0.248 |      0.270 | 0.272 | 1.215 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop               | 0.199 |      0.229 | 0.238 | 0.719 |
| L4 +parser,metric           | retriever,top_k,chunk_size,reranker,prompt,loop,parser,metric | 0.000 |      0.000 | 0.042 | 0.000 |
| E1 metric                   | metric                                                        | 0.164 |      0.189 | 0.209 | 0.839 |
| E2 parser,metric            | parser,metric                                                 | 0.110 |      0.143 | 0.171 | 0.619 |
| E3 +prompt                  | parser,metric,prompt                                          | 0.020 |      0.037 | 0.082 | 0.284 |

### Shapley (VDR reduction)
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| metric     |               0.167 |             0.069 |            0.367 |
| prompt     |               0.087 |             0.016 |            0.191 |
| parser     |               0.078 |             0.027 |            0.171 |
| loop       |               0.033 |             0.002 |            0.071 |
| chunk_size |               0.027 |             0.001 |            0.060 |
| top_k      |               0.027 |             0.001 |            0.059 |
| reranker   |               0.023 |             0.001 |            0.051 |
| retriever  |               0.014 |             0.000 |            0.030 |

### Shapley, noise-aware
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| metric     |               0.114 |             0.092 |            0.445 |
| prompt     |               0.064 |             0.037 |            0.250 |
| parser     |               0.059 |             0.033 |            0.232 |
| loop       |               0.008 |             0.005 |            0.032 |
| chunk_size |               0.003 |             0.003 |            0.013 |
| top_k      |               0.003 |             0.001 |            0.012 |
| reranker   |               0.003 |             0.002 |            0.012 |
| retriever  |               0.001 |             0.000 |            0.003 |

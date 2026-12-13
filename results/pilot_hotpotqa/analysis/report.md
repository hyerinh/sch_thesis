# Harness analysis: `pilot_hotpotqa`
score = `tagged:acc` · 6 models × 64 harnesses × 100 questions · varying factors: retriever, chunk_size, top_k, reranker, prompt, loop

## 1. Per-model score range across harnesses
| model          |   mean |   min |   max |   range |
|:---------------|-------:|------:|------:|--------:|
| Gemma-2-2B     |  0.414 | 0.340 | 0.510 |   0.170 |
| Granite-3.3-2B |  0.465 | 0.330 | 0.570 |   0.240 |
| Llama-3.2-3B   |  0.458 | 0.350 | 0.540 |   0.190 |
| Phi-4-mini     |  0.443 | 0.320 | 0.550 |   0.230 |
| Qwen2.5-1.5B   |  0.330 | 0.220 | 0.440 |   0.220 |
| Qwen2.5-3B     |  0.363 | 0.270 | 0.450 |   0.180 |

## 2. Variance decomposition (Zhang et al. 2026, Eq. 1)
| component | value | 95% CI |
|---|---|---|
| share MV (model) | 0.551 | [0.342, 0.575] |
| share HV (harness) | 0.198 | [0.137, 0.295] |
| share M×H (interaction) | 0.251 | |
| HV̄ / MV̄ | 0.56 | [0.51, 0.88] |
| partial η² (M×H) | 0.016 | F=1.62, p=2.5e-11 |

## 3. Pairwise reversals (paired bootstrap per harness)
| model_a        | model_b        |   mean_diff |   min_diff |   max_diff |   a_wins |   b_wins |   ties |   sig_a_wins |   sig_b_wins |   flip_rate | sig_reversal   |
|:---------------|:---------------|------------:|-----------:|-----------:|---------:|---------:|-------:|-------------:|-------------:|------------:|:---------------|
| Gemma-2-2B     | Granite-3.3-2B |      -0.051 |     -0.120 |      0.040 |        5 |       58 |      1 |            0 |            7 |       0.144 | False          |
| Gemma-2-2B     | Llama-3.2-3B   |      -0.044 |     -0.120 |      0.070 |        5 |       54 |      5 |            0 |           10 |       0.134 | False          |
| Gemma-2-2B     | Phi-4-mini     |      -0.029 |     -0.140 |      0.050 |       15 |       40 |      9 |            0 |            9 |       0.298 | False          |
| Gemma-2-2B     | Qwen2.5-1.5B   |       0.084 |     -0.010 |      0.190 |       60 |        2 |      2 |           29 |            0 |       0.060 | False          |
| Gemma-2-2B     | Qwen2.5-3B     |       0.051 |     -0.080 |      0.170 |       51 |       10 |      3 |           11 |            1 |       0.253 | True           |
| Granite-3.3-2B | Llama-3.2-3B   |       0.007 |     -0.130 |      0.090 |       33 |       25 |      6 |            1 |            1 |       0.409 | True           |
| Granite-3.3-2B | Phi-4-mini     |       0.022 |     -0.060 |      0.110 |       46 |       15 |      3 |            2 |            0 |       0.342 | False          |
| Granite-3.3-2B | Qwen2.5-1.5B   |       0.135 |      0.030 |      0.290 |       64 |        0 |      0 |           48 |            0 |       0.000 | False          |
| Granite-3.3-2B | Qwen2.5-3B     |       0.101 |      0.010 |      0.200 |       64 |        0 |      0 |           36 |            0 |       0.000 | False          |
| Llama-3.2-3B   | Phi-4-mini     |       0.015 |     -0.090 |      0.140 |       34 |       25 |      5 |            7 |            0 |       0.422 | False          |
| Llama-3.2-3B   | Qwen2.5-1.5B   |       0.128 |      0.050 |      0.240 |       64 |        0 |      0 |           46 |            0 |       0.000 | False          |
| Llama-3.2-3B   | Qwen2.5-3B     |       0.095 |     -0.050 |      0.230 |       57 |        3 |      4 |           33 |            0 |       0.085 | False          |
| Phi-4-mini     | Qwen2.5-1.5B   |       0.113 |      0.000 |      0.250 |       63 |        0 |      1 |           32 |            0 |       0.000 | False          |
| Phi-4-mini     | Qwen2.5-3B     |       0.080 |     -0.030 |      0.180 |       61 |        1 |      2 |           27 |            0 |       0.030 | False          |
| Qwen2.5-1.5B   | Qwen2.5-3B     |      -0.033 |     -0.170 |      0.080 |       27 |       35 |      2 |            0 |           17 |       0.469 | False          |

Model pairs with a *significant* reversal: **2 / 15**. Kendall τ between harness pairs: mean 0.586, min -0.071; distinct winners: 4 (win share {'Gemma-2-2B': np.float64(0.031), 'Granite-3.3-2B': np.float64(0.5), 'Llama-3.2-3B': np.float64(0.328), 'Phi-4-mini': np.float64(0.141), 'Qwen2.5-1.5B': np.float64(0.0), 'Qwen2.5-3B': np.float64(0.0)}).

## 4. Disclosure levels → comparison reliability
Admissible comparison = model A under h vs model B under h', h and h' equal on the disclosed factors. VDR = chance two admissible comparisons point opposite ways (ambiguity caused by non-disclosure, 0 at full disclosure); *_bc = bias-corrected for question-sampling noise (2·est − bootstrap mean); MCR_cond = share contradicting the verdict implied by the disclosed setting; MCR = share contradicting the harness-averaged verdict (its floor at full disclosure = generalisation failure of a fully specified comparison); GAP = range of reportable score differences.
| level                       | disclosed                                       |   VDR |   MCR_cond |   MCR |   GAP |   VDR_bc |   MCR_bc |   VDR_boot_mean |   MCR_boot_mean |
|:----------------------------|:------------------------------------------------|------:|-----------:|------:|------:|---------:|---------:|----------------:|----------------:|
| L0 model only               | -                                               | 0.238 |      0.175 | 0.175 | 0.410 |    0.199 |    0.139 |           0.278 |           0.212 |
| L1 +retriever,top_k         | retriever,top_k                                 | 0.224 |      0.177 | 0.169 | 0.307 |    0.186 |    0.131 |           0.262 |           0.208 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker             | 0.174 |      0.141 | 0.152 | 0.161 |    0.145 |    0.113 |           0.204 |           0.191 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop | 0.000 |      0.000 | 0.139 | 0.000 |    0.000 |    0.095 |           0.000 |           0.182 |

### Shapley value of disclosing each factor (VDR reduction)
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| prompt     |               0.061 |             0.036 |            0.257 |
| reranker   |               0.041 |             0.013 |            0.170 |
| loop       |               0.039 |             0.013 |            0.164 |
| chunk_size |               0.038 |             0.009 |            0.159 |
| top_k      |               0.036 |             0.009 |            0.150 |
| retriever  |               0.024 |             0.004 |            0.099 |

### Greedy disclosure order
|   step | added      |   VDR |
|-------:|:-----------|------:|
|      0 | -          | 0.238 |
|      1 | prompt     | 0.202 |
|      2 | chunk_size | 0.184 |
|      3 | top_k      | 0.159 |
|      4 | loop       | 0.128 |
|      5 | reranker   | 0.071 |
|      6 | retriever  | 0.000 |

### Noise-aware version (margin = 0.090, median 95% CI half-width of a paired model difference)
| level                       | disclosed                                       |   VDR |   MCR_cond |   MCR |   GAP |   VDR_bc |   MCR_bc |   VDR_boot_mean |   MCR_boot_mean |
|:----------------------------|:------------------------------------------------|------:|-----------:|------:|------:|---------:|---------:|----------------:|----------------:|
| L0 model only               | -                                               | 0.007 |      0.020 | 0.020 | 0.410 |    0.000 |    0.002 |           0.018 |           0.039 |
| L1 +retriever,top_k         | retriever,top_k                                 | 0.008 |      0.022 | 0.021 | 0.307 |    0.000 |    0.004 |           0.017 |           0.038 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker             | 0.002 |      0.005 | 0.009 | 0.161 |    0.000 |    0.000 |           0.006 |           0.025 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop | 0.000 |      0.000 | 0.003 | 0.000 |    0.000 |    0.000 |           0.000 |           0.019 |

### Shapley value, noise-aware
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| loop       |               0.002 |             0.003 |            0.274 |
| reranker   |               0.002 |             0.002 |            0.273 |
| chunk_size |               0.001 |             0.002 |            0.214 |
| prompt     |               0.001 |             0.002 |            0.211 |
| top_k      |               0.000 |            -0.001 |            0.019 |
| retriever  |               0.000 |            -0.000 |            0.008 |

## 5. Factor ANOVA on cell means (type II)
|                        |    sum_sq |   df |         F |      PR(>F) |   share_SS |
|:-----------------------|----------:|-----:|----------:|------------:|-----------:|
| C(model)               | 0.9536    |    5 | 198.9     |   6.589e-99 |  0.5508    |
| Residual               | 0.328     |  342 | nan       | nan         |  0.1894    |
| C(model):C(prompt)     | 0.1721    |    5 |  35.89    |   1.647e-29 |  0.0994    |
| C(loop)                | 0.0782    |    1 |  81.55    |   1.271e-17 |  0.04517   |
| C(reranker)            | 0.06773   |    1 |  70.64    |   1.171e-15 |  0.03912   |
| C(chunk_size)          | 0.0495    |    1 |  51.63    |   4.237e-12 |  0.02859   |
| C(model):C(chunk_size) | 0.02726   |    5 |   5.687   |   4.701e-05 |  0.01575   |
| C(model):C(loop)       | 0.02581   |    5 |   5.383   |   8.843e-05 |  0.01491   |
| C(model):C(reranker)   | 0.01163   |    5 |   2.425   |   0.03522   |  0.006716  |
| C(model):C(top_k)      | 0.01001   |    5 |   2.087   |   0.06651   |  0.005781  |
| C(retriever)           | 0.006501  |    1 |   6.78    |   0.009623  |  0.003755  |
| C(model):C(retriever)  | 0.000849  |    5 |   0.1771  |   0.9711    |  0.0004904 |
| C(top_k)               | 0.0001042 |    1 |   0.1086  |   0.7419    |  6.017e-05 |
| C(prompt)              | 3.75e-05  |    1 |   0.03911 |   0.8434    |  2.166e-05 |

## 6. Harness distance vs. instability
|   distance |   n_pairs |   mean_abs_score_change |   pair_flip_prob |
|-----------:|----------:|------------------------:|-----------------:|
|      1.000 |   192.000 |                   0.038 |            0.133 |
|      2.000 |   480.000 |                   0.046 |            0.161 |
|      3.000 |   640.000 |                   0.052 |            0.179 |
|      4.000 |   480.000 |                   0.056 |            0.191 |
|      5.000 |   192.000 |                   0.059 |            0.208 |
|      6.000 |    32.000 |                   0.060 |            0.210 |

## 7. Evaluation-layer choice (parser × metric)
| model          |   strict:em |   strict:f1 |   strict:acc |   tagged:em |   tagged:f1 |   tagged:acc |
|:---------------|------------:|------------:|-------------:|------------:|------------:|-------------:|
| Gemma-2-2B     |       0.177 |       0.297 |        0.499 |       0.360 |       0.495 |        0.414 |
| Granite-3.3-2B |       0.151 |       0.281 |        0.522 |       0.279 |       0.430 |        0.465 |
| Llama-3.2-3B   |       0.190 |       0.280 |        0.534 |       0.375 |       0.501 |        0.458 |
| Phi-4-mini     |       0.154 |       0.322 |        0.493 |       0.307 |       0.454 |        0.443 |
| Qwen2.5-1.5B   |       0.166 |       0.239 |        0.440 |       0.221 |       0.340 |        0.330 |
| Qwen2.5-3B     |       0.155 |       0.241 |        0.413 |       0.321 |       0.433 |        0.363 |

| score_a    | score_b    |   kendall_tau |
|:-----------|:-----------|--------------:|
| strict:em  | strict:f1  |        -0.200 |
| strict:em  | strict:acc |         0.200 |
| strict:em  | tagged:em  |         0.600 |
| strict:em  | tagged:f1  |         0.467 |
| strict:em  | tagged:acc |        -0.200 |
| strict:f1  | strict:acc |         0.067 |
| strict:f1  | tagged:em  |         0.200 |
| strict:f1  | tagged:f1  |         0.333 |
| strict:f1  | tagged:acc |         0.467 |
| strict:acc | tagged:em  |         0.333 |
| strict:acc | tagged:f1  |         0.467 |
| strict:acc | tagged:acc |         0.600 |
| tagged:em  | tagged:f1  |         0.867 |
| tagged:em  | tagged:acc |         0.200 |
| tagged:f1  | tagged:acc |         0.333 |

## 8. Retrieval diagnostics (gold-title recall of shown context)
| retriever   |   chunk_size | reranker      |   top_k |   gold_recall |   n_ctx_words |
|:------------|-------------:|:--------------|--------:|--------------:|--------------:|
| bm25        |           32 | cross-encoder |       3 |         0.766 |       104.418 |
| bm25        |           32 | cross-encoder |      10 |         0.867 |       351.659 |
| bm25        |           32 | none          |       3 |         0.655 |       106.662 |
| bm25        |           32 | none          |      10 |         0.814 |       359.321 |
| bm25        |          128 | cross-encoder |       3 |         0.812 |       265.461 |
| bm25        |          128 | cross-encoder |      10 |         0.882 |       998.900 |
| bm25        |          128 | none          |       3 |         0.655 |       282.389 |
| bm25        |          128 | none          |      10 |         0.833 |      1017.333 |
| dense       |           32 | cross-encoder |       3 |         0.760 |       104.439 |
| dense       |           32 | cross-encoder |      10 |         0.873 |       345.059 |
| dense       |           32 | none          |       3 |         0.742 |        98.748 |
| dense       |           32 | none          |      10 |         0.834 |       337.668 |
| dense       |          128 | cross-encoder |       3 |         0.812 |       269.889 |
| dense       |          128 | cross-encoder |      10 |         0.903 |       990.519 |
| dense       |          128 | none          |       3 |         0.799 |       266.841 |
| dense       |          128 | none          |      10 |         0.866 |      1023.854 |

## 9. Evaluation layer as harness factors (parser × metric added)
6 models × 384 harnesses (run × parser × metric). share MV 0.042, HV 0.879, M×H 0.080; HV̄/MV̄ 7.89; significant-reversal pairs 13/15; Kendall τ mean 0.248; distinct winners 5.

| model_a        | model_b        |   mean_diff |   min_diff |   max_diff |   a_wins |   b_wins |   sig_a_wins |   sig_b_wins |   flip_rate | sig_reversal   |
|:---------------|:---------------|------------:|-----------:|-----------:|---------:|---------:|-------------:|-------------:|------------:|:---------------|
| Gemma-2-2B     | Granite-3.3-2B |       0.019 |     -0.140 |      0.190 |      208 |      136 |           58 |           26 |       0.385 | True           |
| Gemma-2-2B     | Llama-3.2-3B   |      -0.016 |     -0.150 |      0.119 |      121 |      213 |           35 |           31 |       0.350 | True           |
| Gemma-2-2B     | Phi-4-mini     |       0.012 |     -0.205 |      0.150 |      224 |      109 |           31 |           41 |       0.332 | True           |
| Gemma-2-2B     | Qwen2.5-1.5B   |       0.085 |     -0.050 |      0.350 |      320 |       24 |          162 |            0 |       0.104 | False          |
| Gemma-2-2B     | Qwen2.5-3B     |       0.053 |     -0.080 |      0.230 |      313 |       27 |          119 |            1 |       0.115 | True           |
| Granite-3.3-2B | Llama-3.2-3B   |      -0.035 |     -0.200 |      0.090 |      102 |      237 |           34 |           95 |       0.329 | True           |
| Granite-3.3-2B | Phi-4-mini     |      -0.008 |     -0.224 |      0.120 |      166 |      175 |           11 |           45 |       0.395 | True           |
| Granite-3.3-2B | Qwen2.5-1.5B   |       0.065 |     -0.100 |      0.290 |      282 |       70 |          169 |            2 |       0.268 | True           |
| Granite-3.3-2B | Qwen2.5-3B     |       0.033 |     -0.170 |      0.200 |      232 |      110 |          117 |           16 |       0.347 | True           |
| Llama-3.2-3B   | Phi-4-mini     |       0.027 |     -0.286 |      0.161 |      255 |       83 |           90 |           33 |       0.288 | True           |
| Llama-3.2-3B   | Qwen2.5-1.5B   |       0.100 |     -0.020 |      0.350 |      335 |       12 |          221 |            0 |       0.055 | False          |
| Llama-3.2-3B   | Qwen2.5-3B     |       0.069 |     -0.060 |      0.230 |      291 |       51 |          154 |           25 |       0.202 | True           |
| Phi-4-mini     | Qwen2.5-1.5B   |       0.073 |     -0.090 |      0.300 |      268 |       74 |          139 |            4 |       0.270 | True           |
| Phi-4-mini     | Qwen2.5-3B     |       0.041 |     -0.140 |      0.281 |      257 |       85 |          100 |            7 |       0.297 | True           |
| Qwen2.5-1.5B   | Qwen2.5-3B     |      -0.032 |     -0.290 |      0.120 |      169 |      162 |            8 |          112 |       0.372 | True           |

### Disclosure levels
| level                       | disclosed                                                     |   VDR |   MCR_cond |   MCR |   GAP |   VDR_bc |   MCR_bc |
|:----------------------------|:--------------------------------------------------------------|------:|-----------:|------:|------:|---------:|---------:|
| L0 model only               | -                                                             | 0.455 |      0.388 | 0.388 | 1.283 |    0.456 |    0.388 |
| L1 +retriever,top_k         | retriever,top_k                                               | 0.454 |      0.387 | 0.387 | 1.239 |    0.456 |    0.388 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker                           | 0.449 |      0.383 | 0.386 | 1.161 |    0.455 |    0.388 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop               | 0.407 |      0.349 | 0.378 | 0.691 |    0.424 |    0.382 |
| L4 +parser,metric           | retriever,top_k,chunk_size,reranker,prompt,loop,parser,metric | 0.000 |      0.000 | 0.232 | 0.000 |    0.000 |    0.218 |
| E1 metric                   | metric                                                        | 0.389 |      0.315 | 0.339 | 0.825 |    0.379 |    0.329 |
| E2 parser,metric            | parser,metric                                                 | 0.326 |      0.269 | 0.308 | 0.605 |    0.309 |    0.296 |
| E3 +prompt                  | parser,metric,prompt                                          | 0.211 |      0.155 | 0.251 | 0.279 |    0.185 |    0.237 |

### Noise-aware (margin 0.083)
| level                       | disclosed                                                     |   VDR |   MCR_cond |   MCR |   GAP |
|:----------------------------|:--------------------------------------------------------------|------:|-----------:|------:|------:|
| L0 model only               | -                                                             | 0.199 |      0.243 | 0.243 | 1.283 |
| L1 +retriever,top_k         | retriever,top_k                                               | 0.198 |      0.242 | 0.243 | 1.239 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker                           | 0.191 |      0.235 | 0.238 | 1.161 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop               | 0.153 |      0.190 | 0.207 | 0.691 |
| L4 +parser,metric           | retriever,top_k,chunk_size,reranker,prompt,loop,parser,metric | 0.000 |      0.000 | 0.022 | 0.000 |
| E1 metric                   | metric                                                        | 0.123 |      0.171 | 0.181 | 0.825 |
| E2 parser,metric            | parser,metric                                                 | 0.081 |      0.123 | 0.138 | 0.605 |
| E3 +prompt                  | parser,metric,prompt                                          | 0.005 |      0.013 | 0.041 | 0.279 |

### Shapley (VDR reduction)
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| metric     |               0.162 |             0.066 |            0.356 |
| prompt     |               0.097 |             0.024 |            0.214 |
| parser     |               0.076 |             0.026 |            0.167 |
| top_k      |               0.028 |             0.001 |            0.061 |
| chunk_size |               0.026 |             0.001 |            0.057 |
| loop       |               0.024 |             0.001 |            0.053 |
| reranker   |               0.023 |             0.001 |            0.051 |
| retriever  |               0.018 |             0.000 |            0.040 |

### Shapley, noise-aware
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| metric     |               0.083 |             0.077 |            0.416 |
| parser     |               0.054 |             0.030 |            0.270 |
| prompt     |               0.053 |             0.032 |            0.266 |
| reranker   |               0.003 |             0.002 |            0.014 |
| loop       |               0.002 |             0.002 |            0.012 |
| chunk_size |               0.002 |             0.001 |            0.009 |
| top_k      |               0.002 |             0.000 |            0.009 |
| retriever  |               0.001 |             0.000 |            0.005 |

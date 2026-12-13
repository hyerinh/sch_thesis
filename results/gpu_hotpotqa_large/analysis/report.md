# Harness analysis: `gpu_hotpotqa_large`
score = `tagged:acc` · 4 models × 64 harnesses × 200 questions · varying factors: retriever, chunk_size, top_k, reranker, prompt, loop

## 1. Per-model score range across harnesses
| model          |   mean |   min |   max |   range |
|:---------------|-------:|------:|------:|--------:|
| Gemma-2-9B     |  0.568 | 0.410 | 0.640 |   0.230 |
| Granite-3.3-8B |  0.567 | 0.420 | 0.655 |   0.235 |
| Llama-3.1-8B   |  0.542 | 0.390 | 0.610 |   0.220 |
| Qwen2.5-7B     |  0.505 | 0.365 | 0.595 |   0.230 |

## 2. Variance decomposition (Zhang et al. 2026, Eq. 1)
| component | value | 95% CI |
|---|---|---|
| share MV (model) | 0.192 | [0.105, 0.268] |
| share HV (harness) | 0.716 | [0.551, 0.769] |
| share M×H (interaction) | 0.093 | |
| HV̄ / MV̄ | 2.84 | [1.63, 3.87] |
| partial η² (M×H) | 0.006 | F=1.19, p=0.037 |

## 3. Pairwise reversals (paired bootstrap per harness)
| model_a        | model_b        |   mean_diff |   min_diff |   max_diff |   a_wins |   b_wins |   ties |   sig_a_wins |   sig_b_wins |   flip_rate | sig_reversal   |
|:---------------|:---------------|------------:|-----------:|-----------:|---------:|---------:|-------:|-------------:|-------------:|------------:|:---------------|
| Gemma-2-9B     | Granite-3.3-8B |       0.001 |     -0.075 |      0.080 |       30 |       31 |      3 |            2 |            2 |       0.461 | True           |
| Gemma-2-9B     | Llama-3.1-8B   |       0.026 |     -0.045 |      0.080 |       54 |       10 |      0 |            6 |            0 |       0.268 | False          |
| Gemma-2-9B     | Qwen2.5-7B     |       0.063 |      0.000 |      0.110 |       63 |        0 |      1 |           36 |            0 |       0.000 | False          |
| Granite-3.3-8B | Llama-3.1-8B   |       0.025 |     -0.065 |      0.100 |       46 |       15 |      3 |           12 |            1 |       0.342 | True           |
| Granite-3.3-8B | Qwen2.5-7B     |       0.062 |     -0.010 |      0.115 |       62 |        2 |      0 |           31 |            0 |       0.062 | False          |
| Llama-3.1-8B   | Qwen2.5-7B     |       0.037 |     -0.025 |      0.090 |       56 |        3 |      5 |           17 |            0 |       0.083 | False          |

Model pairs with a *significant* reversal: **2 / 6**. Kendall τ between harness pairs: mean 0.552, min -0.913; distinct winners: 3 (win share {'Gemma-2-9B': np.float64(0.484), 'Granite-3.3-8B': np.float64(0.469), 'Llama-3.1-8B': np.float64(0.047), 'Qwen2.5-7B': np.float64(0.0)}).

## 4. Disclosure levels → comparison reliability
Admissible comparison = model A under h vs model B under h', h and h' equal on the disclosed factors. VDR = chance two admissible comparisons point opposite ways (ambiguity caused by non-disclosure, 0 at full disclosure); *_bc = bias-corrected for question-sampling noise (2·est − bootstrap mean); MCR_cond = share contradicting the verdict implied by the disclosed setting; MCR = share contradicting the harness-averaged verdict (its floor at full disclosure = generalisation failure of a fully specified comparison); GAP = range of reportable score differences.
| level                       | disclosed                                       |   VDR |   MCR_cond |   MCR |   GAP |   VDR_bc |   MCR_bc |   VDR_boot_mean |   MCR_boot_mean |
|:----------------------------|:------------------------------------------------|------:|-----------:|------:|------:|---------:|---------:|----------------:|----------------:|
| L0 model only               | -                                               | 0.391 |      0.308 | 0.308 | 0.458 |    0.380 |    0.298 |           0.401 |           0.318 |
| L1 +retriever,top_k         | retriever,top_k                                 | 0.377 |      0.294 | 0.298 | 0.332 |    0.371 |    0.287 |           0.384 |           0.308 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker             | 0.351 |      0.270 | 0.284 | 0.196 |    0.360 |    0.282 |           0.342 |           0.286 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop | 0.000 |      0.000 | 0.159 | 0.000 |    0.000 |    0.127 |           0.000 |           0.190 |

### Shapley value of disclosing each factor (VDR reduction)
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| loop       |               0.151 |             0.078 |            0.386 |
| top_k      |               0.062 |             0.014 |            0.159 |
| prompt     |               0.053 |             0.013 |            0.137 |
| chunk_size |               0.051 |             0.008 |            0.131 |
| reranker   |               0.045 |             0.005 |            0.115 |
| retriever  |               0.028 |             0.001 |            0.072 |

### Greedy disclosure order
|   step | added      |   VDR |
|-------:|:-----------|------:|
|      0 | -          | 0.391 |
|      1 | loop       | 0.313 |
|      2 | prompt     | 0.285 |
|      3 | top_k      | 0.246 |
|      4 | chunk_size | 0.188 |
|      5 | reranker   | 0.102 |
|      6 | retriever  | 0.000 |

### Noise-aware version (margin = 0.057, median 95% CI half-width of a paired model difference)
| level                       | disclosed                                       |   VDR |   MCR_cond |   MCR |   GAP |   VDR_bc |   MCR_bc |   VDR_boot_mean |   MCR_boot_mean |
|:----------------------------|:------------------------------------------------|------:|-----------:|------:|------:|---------:|---------:|----------------:|----------------:|
| L0 model only               | -                                               | 0.076 |      0.115 | 0.115 | 0.458 |    0.058 |    0.100 |           0.093 |           0.129 |
| L1 +retriever,top_k         | retriever,top_k                                 | 0.069 |      0.100 | 0.104 | 0.332 |    0.053 |    0.088 |           0.085 |           0.120 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker             | 0.049 |      0.078 | 0.084 | 0.196 |    0.038 |    0.068 |           0.060 |           0.100 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop | 0.000 |      0.000 | 0.008 | 0.000 |    0.000 |    0.000 |           0.000 |           0.023 |

### Shapley value, noise-aware
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| loop       |               0.048 |             0.048 |            0.633 |
| top_k      |               0.009 |             0.005 |            0.112 |
| chunk_size |               0.006 |             0.006 |            0.082 |
| reranker   |               0.006 |             0.005 |            0.080 |
| prompt     |               0.005 |             0.008 |            0.067 |
| retriever  |               0.002 |             0.001 |            0.025 |

## 5. Factor ANOVA on cell means (type II)
|                        |    sum_sq |   df |        F |      PR(>F) |   share_SS |
|:-----------------------|----------:|-----:|---------:|------------:|-----------:|
| C(loop)                | 0.3321    |    1 | 462.5    |   8.826e-57 |   0.3764   |
| C(model)               | 0.1691    |    3 |  78.51   |   6.453e-35 |   0.1916   |
| Residual               | 0.1637    |  228 | nan      | nan         |   0.1855   |
| C(chunk_size)          | 0.07156   |    1 |  99.67   |   1.05e-19  |   0.0811   |
| C(reranker)            | 0.04703   |    1 |  65.52   |   3.439e-14 |   0.05331  |
| C(top_k)               | 0.04228   |    1 |  58.89   |   4.825e-13 |   0.04792  |
| C(model):C(prompt)     | 0.02062   |    3 |   9.574  |   5.583e-06 |   0.02337  |
| C(retriever)           | 0.0141    |    1 |  19.64   |   1.451e-05 |   0.01598  |
| C(prompt)              | 0.01129   |    1 |  15.72   |   9.809e-05 |   0.0128   |
| C(model):C(reranker)   | 0.00396   |    3 |   1.839  |   0.1409    |   0.004488 |
| C(model):C(retriever)  | 0.003657  |    3 |   1.698  |   0.1683    |   0.004145 |
| C(model):C(top_k)      | 0.001188  |    3 |   0.5515 |   0.6476    |   0.001346 |
| C(model):C(chunk_size) | 0.0009102 |    3 |   0.4226 |   0.737     |   0.001032 |
| C(model):C(loop)       | 0.0008461 |    3 |   0.3928 |   0.7583    |   0.000959 |

## 6. Harness distance vs. instability
|   distance |   n_pairs |   mean_abs_score_change |   pair_flip_prob |
|-----------:|----------:|------------------------:|-----------------:|
|      1.000 |   192.000 |                   0.039 |            0.161 |
|      2.000 |   480.000 |                   0.051 |            0.181 |
|      3.000 |   640.000 |                   0.061 |            0.205 |
|      4.000 |   480.000 |                   0.068 |            0.223 |
|      5.000 |   192.000 |                   0.075 |            0.231 |
|      6.000 |    32.000 |                   0.079 |            0.255 |

## 7. Evaluation-layer choice (parser × metric)
| model          |   strict:em |   strict:f1 |   strict:acc |   tagged:em |   tagged:f1 |   tagged:acc |
|:---------------|------------:|------------:|-------------:|------------:|------------:|-------------:|
| Gemma-2-9B     |       0.260 |       0.384 |        0.621 |       0.515 |       0.635 |        0.568 |
| Granite-3.3-8B |       0.163 |       0.310 |        0.616 |       0.343 |       0.513 |        0.568 |
| Llama-3.1-8B   |       0.201 |       0.296 |        0.620 |       0.425 |       0.552 |        0.542 |
| Qwen2.5-7B     |       0.227 |       0.319 |        0.563 |       0.459 |       0.579 |        0.505 |

| score_a    | score_b    |   kendall_tau |
|:-----------|:-----------|--------------:|
| strict:em  | strict:f1  |         0.667 |
| strict:em  | strict:acc |         0.333 |
| strict:em  | tagged:em  |         1.000 |
| strict:em  | tagged:f1  |         1.000 |
| strict:em  | tagged:acc |         0.000 |
| strict:f1  | strict:acc |         0.000 |
| strict:f1  | tagged:em  |         0.667 |
| strict:f1  | tagged:f1  |         0.667 |
| strict:f1  | tagged:acc |         0.333 |
| strict:acc | tagged:em  |         0.333 |
| strict:acc | tagged:f1  |         0.333 |
| strict:acc | tagged:acc |         0.667 |
| tagged:em  | tagged:f1  |         1.000 |
| tagged:em  | tagged:acc |         0.000 |
| tagged:f1  | tagged:acc |         0.000 |

## 8. Retrieval diagnostics (gold-title recall of shown context)
| retriever   |   chunk_size | reranker      |   top_k |   gold_recall |   n_ctx_words |
|:------------|-------------:|:--------------|--------:|--------------:|--------------:|
| bm25        |           32 | cross-encoder |       3 |         0.807 |       109.051 |
| bm25        |           32 | cross-encoder |      10 |         0.892 |       365.197 |
| bm25        |           32 | none          |       3 |         0.704 |       110.707 |
| bm25        |           32 | none          |      10 |         0.848 |       375.341 |
| bm25        |          128 | cross-encoder |       3 |         0.835 |       267.056 |
| bm25        |          128 | cross-encoder |      10 |         0.903 |      1016.520 |
| bm25        |          128 | none          |       3 |         0.713 |       282.104 |
| bm25        |          128 | none          |      10 |         0.869 |      1043.439 |
| dense       |           32 | cross-encoder |       3 |         0.806 |       109.000 |
| dense       |           32 | cross-encoder |      10 |         0.894 |       356.648 |
| dense       |           32 | none          |       3 |         0.773 |       103.567 |
| dense       |           32 | none          |      10 |         0.866 |       345.214 |
| dense       |          128 | cross-encoder |       3 |         0.835 |       270.588 |
| dense       |          128 | cross-encoder |      10 |         0.915 |      1006.106 |
| dense       |          128 | none          |       3 |         0.807 |       272.953 |
| dense       |          128 | none          |      10 |         0.892 |      1026.951 |

## 9. Evaluation layer as harness factors (parser × metric added)
4 models × 384 harnesses (run × parser × metric). share MV 0.020, HV 0.945, M×H 0.034; HV̄/MV̄ 17.96; significant-reversal pairs 5/6; Kendall τ mean 0.285; distinct winners 3.

| model_a        | model_b        |   mean_diff |   min_diff |   max_diff |   a_wins |   b_wins |   sig_a_wins |   sig_b_wins |   flip_rate | sig_reversal   |
|:---------------|:---------------|------------:|-----------:|-----------:|---------:|---------:|-------------:|-------------:|------------:|:---------------|
| Gemma-2-9B     | Granite-3.3-8B |       0.078 |     -0.085 |      0.280 |      267 |       82 |          201 |           13 |       0.298 | True           |
| Gemma-2-9B     | Llama-3.1-8B   |       0.058 |     -0.130 |      0.222 |      317 |       37 |          217 |            9 |       0.160 | True           |
| Gemma-2-9B     | Qwen2.5-7B     |       0.055 |     -0.060 |      0.207 |      350 |        3 |          222 |            0 |       0.014 | False          |
| Granite-3.3-8B | Llama-3.1-8B   |      -0.021 |     -0.190 |      0.102 |      120 |      225 |           47 |           94 |       0.367 | True           |
| Granite-3.3-8B | Qwen2.5-7B     |      -0.023 |     -0.200 |      0.115 |      155 |      197 |           99 |          147 |       0.415 | True           |
| Llama-3.1-8B   | Qwen2.5-7B     |      -0.003 |     -0.100 |      0.130 |      141 |      203 |           52 |           74 |       0.389 | True           |

### Disclosure levels
| level                       | disclosed                                                     |   VDR |   MCR_cond |   MCR |   GAP |   VDR_bc |   MCR_bc |
|:----------------------------|:--------------------------------------------------------------|------:|-----------:|------:|------:|---------:|---------:|
| L0 model only               | -                                                             | 0.466 |      0.406 | 0.406 | 1.508 |    0.468 |    0.410 |
| L1 +retriever,top_k         | retriever,top_k                                               | 0.465 |      0.405 | 0.405 | 1.478 |    0.467 |    0.409 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker                           | 0.463 |      0.399 | 0.403 | 1.422 |    0.466 |    0.407 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop               | 0.413 |      0.363 | 0.376 | 0.823 |    0.421 |    0.380 |
| L4 +parser,metric           | retriever,top_k,chunk_size,reranker,prompt,loop,parser,metric | 0.000 |      0.000 | 0.234 | 0.000 |    0.000 |    0.224 |
| E1 metric                   | metric                                                        | 0.402 |      0.314 | 0.364 | 0.984 |    0.398 |    0.362 |
| E2 parser,metric            | parser,metric                                                 | 0.346 |      0.283 | 0.340 | 0.691 |    0.339 |    0.337 |
| E3 +prompt                  | parser,metric,prompt                                          | 0.252 |      0.184 | 0.287 | 0.346 |    0.241 |    0.281 |

### Noise-aware (margin 0.055)
| level                       | disclosed                                                     |   VDR |   MCR_cond |   MCR |   GAP |
|:----------------------------|:--------------------------------------------------------------|------:|-----------:|------:|------:|
| L0 model only               | -                                                             | 0.283 |      0.306 | 0.306 | 1.508 |
| L1 +retriever,top_k         | retriever,top_k                                               | 0.280 |      0.304 | 0.305 | 1.478 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker                           | 0.274 |      0.296 | 0.300 | 1.422 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop               | 0.205 |      0.239 | 0.254 | 0.823 |
| L4 +parser,metric           | retriever,top_k,chunk_size,reranker,prompt,loop,parser,metric | 0.000 |      0.000 | 0.086 | 0.000 |
| E1 metric                   | metric                                                        | 0.212 |      0.217 | 0.258 | 0.984 |
| E2 parser,metric            | parser,metric                                                 | 0.146 |      0.173 | 0.218 | 0.691 |
| E3 +prompt                  | parser,metric,prompt                                          | 0.050 |      0.062 | 0.136 | 0.346 |

### Shapley (VDR reduction)
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| metric     |               0.174 |             0.064 |            0.373 |
| prompt     |               0.089 |             0.027 |            0.190 |
| parser     |               0.070 |             0.017 |            0.149 |
| loop       |               0.058 |             0.004 |            0.123 |
| top_k      |               0.024 |             0.001 |            0.050 |
| chunk_size |               0.021 |             0.000 |            0.045 |
| reranker   |               0.020 |             0.001 |            0.043 |
| retriever  |               0.012 |             0.000 |            0.026 |

### Shapley, noise-aware
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| metric     |               0.108 |             0.071 |            0.381 |
| prompt     |               0.074 |             0.038 |            0.261 |
| parser     |               0.063 |             0.030 |            0.224 |
| loop       |               0.024 |             0.016 |            0.086 |
| top_k      |               0.005 |             0.002 |            0.017 |
| chunk_size |               0.004 |             0.002 |            0.014 |
| reranker   |               0.004 |             0.002 |            0.013 |
| retriever  |               0.001 |             0.000 |            0.004 |

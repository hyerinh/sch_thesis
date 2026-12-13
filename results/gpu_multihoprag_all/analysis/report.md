# Harness analysis: `gpu_multihoprag_all`
score = `tagged:acc` · 8 models × 64 harnesses × 200 questions · varying factors: retriever, chunk_size, top_k, reranker, prompt, loop

## 1. Per-model score range across harnesses
| model          |   mean |   min |   max |   range |
|:---------------|-------:|------:|------:|--------:|
| Gemma-2-2B     |  0.625 | 0.480 | 0.755 |   0.275 |
| Gemma-2-9B     |  0.654 | 0.505 | 0.780 |   0.275 |
| Granite-3.3-2B |  0.601 | 0.510 | 0.690 |   0.180 |
| Granite-3.3-8B |  0.609 | 0.470 | 0.695 |   0.225 |
| Llama-3.1-8B   |  0.530 | 0.320 | 0.720 |   0.400 |
| Llama-3.2-3B   |  0.539 | 0.400 | 0.675 |   0.275 |
| Phi-4-mini     |  0.674 | 0.570 | 0.775 |   0.205 |
| Qwen2.5-7B     |  0.720 | 0.655 | 0.790 |   0.135 |

## 2. Variance decomposition (Zhang et al. 2026, Eq. 1)
| component | value | 95% CI |
|---|---|---|
| share MV (model) | 0.367 | [0.273, 0.436] |
| share HV (harness) | 0.305 | [0.233, 0.369] |
| share M×H (interaction) | 0.328 | |
| HV̄ / MV̄ | 0.91 | [0.75, 1.13] |
| partial η² (M×H) | 0.038 | F=7.78, p=0 |

## 3. Pairwise reversals (paired bootstrap per harness)
| model_a        | model_b        |   mean_diff |   min_diff |   max_diff |   a_wins |   b_wins |   ties |   sig_a_wins |   sig_b_wins |   flip_rate | sig_reversal   |
|:---------------|:---------------|------------:|-----------:|-----------:|---------:|---------:|-------:|-------------:|-------------:|------------:|:---------------|
| Gemma-2-2B     | Gemma-2-9B     |      -0.030 |     -0.185 |      0.145 |       13 |       49 |      2 |            3 |           11 |       0.316 | True           |
| Gemma-2-2B     | Granite-3.3-2B |       0.024 |     -0.155 |      0.125 |       39 |       24 |      1 |           23 |            6 |       0.464 | True           |
| Gemma-2-2B     | Granite-3.3-8B |       0.015 |     -0.190 |      0.225 |       35 |       28 |      1 |           27 |           25 |       0.486 | True           |
| Gemma-2-2B     | Llama-3.1-8B   |       0.094 |      0.000 |      0.215 |       63 |        0 |      1 |           38 |            0 |       0.000 | False          |
| Gemma-2-2B     | Llama-3.2-3B   |       0.085 |      0.015 |      0.145 |       64 |        0 |      0 |           40 |            0 |       0.000 | False          |
| Gemma-2-2B     | Phi-4-mini     |      -0.049 |     -0.170 |      0.040 |       13 |       49 |      2 |            0 |           22 |       0.316 | False          |
| Gemma-2-2B     | Qwen2.5-7B     |      -0.096 |     -0.290 |      0.040 |       10 |       47 |      7 |            0 |           28 |       0.233 | False          |
| Gemma-2-9B     | Granite-3.3-2B |       0.053 |     -0.040 |      0.160 |       51 |       11 |      2 |           23 |            0 |       0.278 | False          |
| Gemma-2-9B     | Granite-3.3-8B |       0.045 |     -0.145 |      0.225 |       34 |       30 |      0 |           29 |           16 |       0.506 | True           |
| Gemma-2-9B     | Llama-3.1-8B   |       0.124 |     -0.005 |      0.340 |       63 |        1 |      0 |           35 |            0 |       0.031 | False          |
| Gemma-2-9B     | Llama-3.2-3B   |       0.115 |     -0.035 |      0.275 |       61 |        3 |      0 |           51 |            0 |       0.091 | False          |
| Gemma-2-9B     | Phi-4-mini     |      -0.020 |     -0.120 |      0.055 |       25 |       39 |      0 |            0 |           11 |       0.484 | False          |
| Gemma-2-9B     | Qwen2.5-7B     |      -0.066 |     -0.210 |      0.070 |       25 |       37 |      2 |            0 |           32 |       0.459 | False          |
| Granite-3.3-2B | Granite-3.3-8B |      -0.009 |     -0.115 |      0.120 |       30 |       33 |      1 |           10 |           18 |       0.491 | True           |
| Granite-3.3-2B | Llama-3.1-8B   |       0.071 |     -0.090 |      0.285 |       38 |       23 |      3 |           27 |            4 |       0.434 | True           |
| Granite-3.3-2B | Llama-3.2-3B   |       0.062 |     -0.070 |      0.210 |       54 |       10 |      0 |           23 |            0 |       0.268 | False          |
| Granite-3.3-2B | Phi-4-mini     |      -0.073 |     -0.125 |      0.005 |        1 |       63 |      0 |            0 |           34 |       0.031 | False          |
| Granite-3.3-2B | Qwen2.5-7B     |      -0.120 |     -0.215 |     -0.025 |        0 |       64 |      0 |            0 |           52 |       0.000 | False          |
| Granite-3.3-8B | Llama-3.1-8B   |       0.079 |     -0.185 |      0.330 |       35 |       29 |      0 |           31 |           19 |       0.503 | True           |
| Granite-3.3-8B | Llama-3.2-3B   |       0.070 |     -0.110 |      0.265 |       41 |       23 |      0 |           29 |           14 |       0.468 | True           |
| Granite-3.3-8B | Phi-4-mini     |      -0.064 |     -0.195 |      0.060 |       15 |       47 |      2 |            0 |           30 |       0.350 | False          |
| Granite-3.3-8B | Qwen2.5-7B     |      -0.111 |     -0.215 |     -0.025 |        0 |       64 |      0 |            0 |           53 |       0.000 | False          |
| Llama-3.1-8B   | Llama-3.2-3B   |      -0.009 |     -0.135 |      0.080 |       32 |       29 |      3 |            8 |            8 |       0.460 | True           |
| Llama-3.1-8B   | Phi-4-mini     |      -0.144 |     -0.335 |      0.000 |        0 |       63 |      1 |            0 |           41 |       0.000 | False          |
| Llama-3.1-8B   | Qwen2.5-7B     |      -0.190 |     -0.440 |      0.000 |        0 |       62 |      2 |            0 |           41 |       0.000 | False          |
| Llama-3.2-3B   | Phi-4-mini     |      -0.135 |     -0.270 |     -0.035 |        0 |       64 |      0 |            0 |           59 |       0.000 | False          |
| Llama-3.2-3B   | Qwen2.5-7B     |      -0.181 |     -0.355 |     -0.055 |        0 |       64 |      0 |            0 |           61 |       0.000 | False          |
| Phi-4-mini     | Qwen2.5-7B     |      -0.047 |     -0.170 |      0.040 |       21 |       43 |      0 |            0 |           22 |       0.448 | False          |

Model pairs with a *significant* reversal: **9 / 28**. Kendall τ between harness pairs: mean 0.466, min -0.189; distinct winners: 4 (win share {'Gemma-2-2B': np.float64(0.047), 'Gemma-2-9B': np.float64(0.312), 'Granite-3.3-2B': np.float64(0.0), 'Granite-3.3-8B': np.float64(0.0), 'Llama-3.1-8B': np.float64(0.0), 'Llama-3.2-3B': np.float64(0.0), 'Phi-4-mini': np.float64(0.141), 'Qwen2.5-7B': np.float64(0.5)}).

## 4. Disclosure levels → comparison reliability
Admissible comparison = model A under h vs model B under h', h and h' equal on the disclosed factors. VDR = chance two admissible comparisons point opposite ways (ambiguity caused by non-disclosure, 0 at full disclosure); *_bc = bias-corrected for question-sampling noise (2·est − bootstrap mean); MCR_cond = share contradicting the verdict implied by the disclosed setting; MCR = share contradicting the harness-averaged verdict (its floor at full disclosure = generalisation failure of a fully specified comparison); GAP = range of reportable score differences.
| level                       | disclosed                                       |   VDR |   MCR_cond |   MCR |   GAP |   VDR_bc |   MCR_bc |   VDR_boot_mean |   MCR_boot_mean |
|:----------------------------|:------------------------------------------------|------:|-----------:|------:|------:|---------:|---------:|----------------:|----------------:|
| L0 model only               | -                                               | 0.338 |      0.259 | 0.259 | 0.492 |    0.329 |    0.249 |           0.346 |           0.269 |
| L1 +retriever,top_k         | retriever,top_k                                 | 0.330 |      0.255 | 0.255 | 0.417 |    0.322 |    0.244 |           0.337 |           0.265 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker             | 0.305 |      0.245 | 0.251 | 0.281 |    0.305 |    0.242 |           0.306 |           0.259 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop | 0.000 |      0.000 | 0.205 | 0.000 |    0.000 |    0.194 |           0.000 |           0.215 |

### Shapley value of disclosing each factor (VDR reduction)
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| prompt     |               0.219 |             0.177 |            0.648 |
| chunk_size |               0.036 |             0.006 |            0.106 |
| retriever  |               0.026 |             0.004 |            0.076 |
| top_k      |               0.021 |             0.003 |            0.063 |
| reranker   |               0.021 |             0.003 |            0.061 |
| loop       |               0.015 |             0.002 |            0.045 |

### Greedy disclosure order
|   step | added      |   VDR |
|-------:|:-----------|------:|
|      0 | -          | 0.338 |
|      1 | prompt     | 0.160 |
|      2 | chunk_size | 0.135 |
|      3 | retriever  | 0.113 |
|      4 | reranker   | 0.083 |
|      5 | top_k      | 0.048 |
|      6 | loop       | 0.000 |

### Noise-aware version (margin = 0.070, median 95% CI half-width of a paired model difference)
| level                       | disclosed                                       |   VDR |   MCR_cond |   MCR |   GAP |   VDR_bc |   MCR_bc |   VDR_boot_mean |   MCR_boot_mean |
|:----------------------------|:------------------------------------------------|------:|-----------:|------:|------:|---------:|---------:|----------------:|----------------:|
| L0 model only               | -                                               | 0.094 |      0.111 | 0.111 | 0.492 |    0.088 |    0.104 |           0.101 |           0.119 |
| L1 +retriever,top_k         | retriever,top_k                                 | 0.091 |      0.109 | 0.109 | 0.417 |    0.086 |    0.103 |           0.096 |           0.116 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker             | 0.082 |      0.097 | 0.103 | 0.281 |    0.080 |    0.098 |           0.085 |           0.108 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop | 0.000 |      0.000 | 0.057 | 0.000 |    0.000 |    0.049 |           0.000 |           0.065 |

### Shapley value, noise-aware
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| prompt     |               0.085 |             0.088 |            0.899 |
| chunk_size |               0.003 |             0.003 |            0.033 |
| retriever  |               0.002 |             0.002 |            0.021 |
| top_k      |               0.002 |             0.002 |            0.018 |
| loop       |               0.002 |             0.002 |            0.017 |
| reranker   |               0.001 |             0.001 |            0.013 |

## 5. Factor ANOVA on cell means (type II)
|                        |   sum_sq |   df |         F |       PR(>F) |   share_SS |
|:-----------------------|---------:|-----:|----------:|-------------:|-----------:|
| C(model)               | 1.872    |    7 |  279.7    |   1.341e-160 |  0.3669    |
| C(model):C(prompt)     | 1.259    |    7 |  188      |   4.451e-130 |  0.2466    |
| C(prompt)              | 1.219    |    1 | 1275      |   3.535e-134 |  0.2389    |
| Residual               | 0.436    |  456 |  nan      | nan          |  0.08545   |
| C(chunk_size)          | 0.119    |    1 |  124.4    |   1.03e-25   |  0.02332   |
| C(retriever)           | 0.06514  |    1 |   68.12   |   1.672e-15  |  0.01276   |
| C(reranker)            | 0.03356  |    1 |   35.09   |   6.2e-09    |  0.006576  |
| C(model):C(chunk_size) | 0.02994  |    7 |    4.473  |   7.85e-05   |  0.005868  |
| C(model):C(top_k)      | 0.02701  |    7 |    4.035  |   0.000265   |  0.005292  |
| C(model):C(loop)       | 0.02331  |    7 |    3.482  |   0.001198   |  0.004568  |
| C(model):C(retriever)  | 0.01054  |    7 |    1.574  |   0.1409     |  0.002065  |
| C(loop)                | 0.005031 |    1 |    5.262  |   0.02226    |  0.000986  |
| C(model):C(reranker)   | 0.001739 |    7 |    0.2598 |   0.9689     |  0.0003408 |
| C(top_k)               | 0.001428 |    1 |    1.493  |   0.2224     |  0.0002798 |

## 6. Harness distance vs. instability
|   distance |   n_pairs |   mean_abs_score_change |   pair_flip_prob |
|-----------:|----------:|------------------------:|-----------------:|
|      1.000 |   192.000 |                   0.046 |            0.136 |
|      2.000 |   480.000 |                   0.068 |            0.202 |
|      3.000 |   640.000 |                   0.084 |            0.257 |
|      4.000 |   480.000 |                   0.099 |            0.304 |
|      5.000 |   192.000 |                   0.112 |            0.348 |
|      6.000 |    32.000 |                   0.124 |            0.390 |

## 7. Evaluation-layer choice (parser × metric)
| model          |   strict:em |   strict:f1 |   strict:acc |   tagged:em |   tagged:f1 |   tagged:acc |
|:---------------|------------:|------------:|-------------:|------------:|------------:|-------------:|
| Gemma-2-2B     |       0.352 |       0.400 |        0.632 |       0.615 |       0.621 |        0.625 |
| Gemma-2-9B     |       0.362 |       0.469 |        0.667 |       0.645 |       0.651 |        0.654 |
| Granite-3.3-2B |       0.151 |       0.195 |        0.615 |       0.268 |       0.323 |        0.601 |
| Granite-3.3-8B |       0.136 |       0.182 |        0.622 |       0.245 |       0.289 |        0.609 |
| Llama-3.1-8B   |       0.256 |       0.293 |        0.576 |       0.421 |       0.458 |        0.530 |
| Llama-3.2-3B   |       0.224 |       0.259 |        0.573 |       0.406 |       0.445 |        0.539 |
| Phi-4-mini     |       0.153 |       0.222 |        0.704 |       0.311 |       0.366 |        0.674 |
| Qwen2.5-7B     |       0.353 |       0.373 |        0.724 |       0.695 |       0.702 |        0.720 |

| score_a    | score_b    |   kendall_tau |
|:-----------|:-----------|--------------:|
| strict:em  | strict:f1  |         0.929 |
| strict:em  | strict:acc |         0.286 |
| strict:em  | tagged:em  |         0.929 |
| strict:em  | tagged:f1  |         0.929 |
| strict:em  | tagged:acc |         0.214 |
| strict:f1  | strict:acc |         0.214 |
| strict:f1  | tagged:em  |         0.857 |
| strict:f1  | tagged:f1  |         0.857 |
| strict:f1  | tagged:acc |         0.143 |
| strict:acc | tagged:em  |         0.357 |
| strict:acc | tagged:f1  |         0.357 |
| strict:acc | tagged:acc |         0.929 |
| tagged:em  | tagged:f1  |         1.000 |
| tagged:em  | tagged:acc |         0.286 |
| tagged:f1  | tagged:acc |         0.286 |

## 8. Retrieval diagnostics (gold-title recall of shown context)
| retriever   |   chunk_size | reranker      |   top_k |   gold_recall |   n_ctx_words |
|:------------|-------------:|:--------------|--------:|--------------:|--------------:|
| bm25        |          128 | cross-encoder |       3 |         0.465 |       503.997 |
| bm25        |          128 | cross-encoder |      10 |         0.653 |      1541.555 |
| bm25        |          128 | none          |       3 |         0.521 |       508.166 |
| bm25        |          128 | none          |      10 |         0.743 |      1547.446 |
| bm25        |          512 | cross-encoder |       3 |         0.415 |      1550.634 |
| bm25        |          512 | cross-encoder |      10 |         0.428 |      1682.015 |
| bm25        |          512 | none          |       3 |         0.538 |      1578.057 |
| bm25        |          512 | none          |      10 |         0.541 |      1654.995 |
| dense       |          128 | cross-encoder |       3 |         0.473 |       500.028 |
| dense       |          128 | cross-encoder |      10 |         0.616 |      1537.201 |
| dense       |          128 | none          |       3 |         0.460 |       479.183 |
| dense       |          128 | none          |      10 |         0.647 |      1501.481 |
| dense       |          512 | cross-encoder |       3 |         0.404 |      1552.355 |
| dense       |          512 | cross-encoder |      10 |         0.404 |      1693.635 |
| dense       |          512 | none          |       3 |         0.395 |      1538.738 |
| dense       |          512 | none          |      10 |         0.412 |      1674.825 |

## 9. Evaluation layer as harness factors (parser × metric added)
8 models × 384 harnesses (run × parser × metric). share MV 0.144, HV 0.721, M×H 0.135; HV̄/MV̄ 3.07; significant-reversal pairs 20/28; Kendall τ mean 0.403; distinct winners 5.

| model_a        | model_b        |   mean_diff |   min_diff |   max_diff |   a_wins |   b_wins |   sig_a_wins |   sig_b_wins |   flip_rate | sig_reversal   |
|:---------------|:---------------|------------:|-----------:|-----------:|---------:|---------:|-------------:|-------------:|------------:|:---------------|
| Gemma-2-2B     | Gemma-2-9B     |      -0.034 |     -0.196 |      0.145 |       86 |      277 |           18 |           88 |       0.324 | True           |
| Gemma-2-2B     | Granite-3.3-2B |       0.182 |     -0.155 |      0.475 |      312 |       49 |          263 |           15 |       0.208 | True           |
| Gemma-2-2B     | Granite-3.3-8B |       0.194 |     -0.190 |      0.485 |      302 |       61 |          267 |           51 |       0.251 | True           |
| Gemma-2-2B     | Llama-3.1-8B   |       0.119 |      0.000 |      0.340 |      362 |        0 |          283 |            0 |       0.000 | False          |
| Gemma-2-2B     | Llama-3.2-3B   |       0.133 |     -0.025 |      0.300 |      359 |        3 |          290 |            0 |       0.015 | False          |
| Gemma-2-2B     | Phi-4-mini     |       0.136 |     -0.225 |      0.430 |      251 |      110 |          202 |           52 |       0.375 | True           |
| Gemma-2-2B     | Qwen2.5-7B     |      -0.054 |     -0.290 |      0.132 |      127 |      217 |           30 |          111 |       0.375 | True           |
| Gemma-2-9B     | Granite-3.3-2B |       0.216 |     -0.055 |      0.485 |      343 |       19 |          273 |            0 |       0.089 | False          |
| Gemma-2-9B     | Granite-3.3-8B |       0.228 |     -0.145 |      0.495 |      304 |       65 |          275 |           23 |       0.269 | True           |
| Gemma-2-9B     | Llama-3.1-8B   |       0.153 |     -0.020 |      0.400 |      366 |        3 |          296 |            0 |       0.015 | False          |
| Gemma-2-9B     | Llama-3.2-3B   |       0.167 |     -0.035 |      0.380 |      363 |        6 |          315 |            0 |       0.030 | False          |
| Gemma-2-9B     | Phi-4-mini     |       0.170 |     -0.145 |      0.450 |      283 |       86 |          219 |           35 |       0.331 | True           |
| Gemma-2-9B     | Qwen2.5-7B     |      -0.020 |     -0.210 |      0.325 |      186 |      177 |           27 |          115 |       0.448 | True           |
| Granite-3.3-2B | Granite-3.3-8B |       0.012 |     -0.115 |      0.120 |      204 |      143 |           93 |           71 |       0.397 | True           |
| Granite-3.3-2B | Llama-3.1-8B   |      -0.063 |     -0.335 |      0.285 |      120 |      228 |           83 |          153 |       0.372 | True           |
| Granite-3.3-2B | Llama-3.2-3B   |      -0.049 |     -0.255 |      0.210 |      140 |      212 |           68 |          161 |       0.404 | True           |
| Granite-3.3-2B | Phi-4-mini     |      -0.046 |     -0.155 |      0.090 |       57 |      296 |           36 |          193 |       0.229 | True           |
| Granite-3.3-2B | Qwen2.5-7B     |      -0.236 |     -0.550 |      0.000 |        0 |      352 |            0 |          327 |       0.000 | False          |
| Granite-3.3-8B | Llama-3.1-8B   |      -0.075 |     -0.350 |      0.330 |      103 |      248 |           92 |          212 |       0.347 | True           |
| Granite-3.3-8B | Llama-3.2-3B   |      -0.060 |     -0.245 |      0.265 |      115 |      236 |           92 |          205 |       0.369 | True           |
| Granite-3.3-8B | Phi-4-mini     |      -0.058 |     -0.195 |      0.060 |       43 |      308 |            1 |          215 |       0.180 | True           |
| Granite-3.3-8B | Qwen2.5-7B     |      -0.247 |     -0.570 |      0.022 |       27 |      325 |            9 |          294 |       0.119 | True           |
| Llama-3.1-8B   | Llama-3.2-3B   |       0.015 |     -0.135 |      0.140 |      182 |      164 |          104 |           51 |       0.406 | True           |
| Llama-3.1-8B   | Phi-4-mini     |       0.017 |     -0.335 |      0.290 |      153 |      196 |          132 |          124 |       0.408 | True           |
| Llama-3.1-8B   | Qwen2.5-7B     |      -0.172 |     -0.450 |      0.000 |        0 |      348 |            0 |          310 |       0.000 | False          |
| Llama-3.2-3B   | Phi-4-mini     |       0.003 |     -0.270 |      0.205 |      177 |      176 |          142 |          150 |       0.424 | True           |
| Llama-3.2-3B   | Qwen2.5-7B     |      -0.187 |     -0.435 |      0.000 |        0 |      352 |            0 |          346 |       0.000 | False          |
| Phi-4-mini     | Qwen2.5-7B     |      -0.189 |     -0.450 |      0.073 |       73 |      279 |           28 |          222 |       0.277 | True           |

### Disclosure levels
| level                       | disclosed                                                     |   VDR |   MCR_cond |   MCR |   GAP |   VDR_bc |   MCR_bc |
|:----------------------------|:--------------------------------------------------------------|------:|-----------:|------:|------:|---------:|---------:|
| L0 model only               | -                                                             | 0.400 |      0.312 | 0.312 | 1.481 |    0.397 |    0.306 |
| L1 +retriever,top_k         | retriever,top_k                                               | 0.399 |      0.312 | 0.311 | 1.442 |    0.396 |    0.306 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker                           | 0.394 |      0.308 | 0.308 | 1.379 |    0.393 |    0.304 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop               | 0.298 |      0.246 | 0.283 | 0.782 |    0.295 |    0.279 |
| L4 +parser,metric           | retriever,top_k,chunk_size,reranker,prompt,loop,parser,metric | 0.000 |      0.000 | 0.201 | 0.000 |    0.000 |    0.201 |
| E1 metric                   | metric                                                        | 0.348 |      0.260 | 0.301 | 0.925 |    0.345 |    0.299 |
| E2 parser,metric            | parser,metric                                                 | 0.284 |      0.229 | 0.275 | 0.685 |    0.281 |    0.273 |
| E3 +prompt                  | parser,metric,prompt                                          | 0.113 |      0.084 | 0.207 | 0.249 |    0.103 |    0.205 |

### Noise-aware (margin 0.066)
| level                       | disclosed                                                     |   VDR |   MCR_cond |   MCR |   GAP |
|:----------------------------|:--------------------------------------------------------------|------:|-----------:|------:|------:|
| L0 model only               | -                                                             | 0.258 |      0.238 | 0.238 | 1.481 |
| L1 +retriever,top_k         | retriever,top_k                                               | 0.256 |      0.238 | 0.237 | 1.442 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker                           | 0.252 |      0.234 | 0.234 | 1.379 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop               | 0.187 |      0.182 | 0.194 | 0.782 |
| L4 +parser,metric           | retriever,top_k,chunk_size,reranker,prompt,loop,parser,metric | 0.000 |      0.000 | 0.074 | 0.000 |
| E1 metric                   | metric                                                        | 0.194 |      0.173 | 0.210 | 0.925 |
| E2 parser,metric            | parser,metric                                                 | 0.122 |      0.133 | 0.173 | 0.685 |
| E3 +prompt                  | parser,metric,prompt                                          | 0.006 |      0.011 | 0.083 | 0.249 |

### Shapley (VDR reduction)
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| prompt     |               0.138 |             0.068 |            0.345 |
| metric     |               0.128 |             0.052 |            0.320 |
| parser     |               0.068 |             0.032 |            0.171 |
| chunk_size |               0.022 |             0.002 |            0.054 |
| top_k      |               0.013 |             0.001 |            0.032 |
| retriever  |               0.012 |             0.001 |            0.030 |
| reranker   |               0.011 |             0.000 |            0.026 |
| loop       |               0.009 |             0.000 |            0.022 |

### Shapley, noise-aware
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| metric     |               0.095 |             0.064 |            0.366 |
| prompt     |               0.092 |             0.064 |            0.355 |
| parser     |               0.065 |             0.044 |            0.251 |
| chunk_size |               0.003 |             0.002 |            0.012 |
| top_k      |               0.002 |             0.001 |            0.006 |
| retriever  |               0.001 |             0.001 |            0.004 |
| reranker   |               0.001 |             0.000 |            0.003 |
| loop       |               0.001 |             0.001 |            0.003 |

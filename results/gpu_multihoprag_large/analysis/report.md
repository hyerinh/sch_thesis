# Harness analysis: `gpu_multihoprag_large`
score = `tagged:acc` · 4 models × 64 harnesses × 200 questions · varying factors: retriever, chunk_size, top_k, reranker, prompt, loop

## 1. Per-model score range across harnesses
| model          |   mean |   min |   max |   range |
|:---------------|-------:|------:|------:|--------:|
| Gemma-2-9B     |  0.654 | 0.505 | 0.780 |   0.275 |
| Granite-3.3-8B |  0.609 | 0.470 | 0.695 |   0.225 |
| Llama-3.1-8B   |  0.530 | 0.320 | 0.720 |   0.400 |
| Qwen2.5-7B     |  0.720 | 0.655 | 0.790 |   0.135 |

## 2. Variance decomposition (Zhang et al. 2026, Eq. 1)
| component | value | 95% CI |
|---|---|---|
| share MV (model) | 0.395 | [0.307, 0.472] |
| share HV (harness) | 0.183 | [0.136, 0.244] |
| share M×H (interaction) | 0.423 | |
| HV̄ / MV̄ | 0.74 | [0.63, 0.90] |
| partial η² (M×H) | 0.067 | F=14.34, p=0 |

## 3. Pairwise reversals (paired bootstrap per harness)
| model_a        | model_b        |   mean_diff |   min_diff |   max_diff |   a_wins |   b_wins |   ties |   sig_a_wins |   sig_b_wins |   flip_rate | sig_reversal   |
|:---------------|:---------------|------------:|-----------:|-----------:|---------:|---------:|-------:|-------------:|-------------:|------------:|:---------------|
| Gemma-2-9B     | Granite-3.3-8B |       0.045 |     -0.145 |      0.225 |       34 |       30 |      0 |           29 |           16 |       0.506 | True           |
| Gemma-2-9B     | Llama-3.1-8B   |       0.124 |     -0.005 |      0.340 |       63 |        1 |      0 |           35 |            0 |       0.031 | False          |
| Gemma-2-9B     | Qwen2.5-7B     |      -0.066 |     -0.210 |      0.070 |       25 |       37 |      2 |            0 |           32 |       0.459 | False          |
| Granite-3.3-8B | Llama-3.1-8B   |       0.079 |     -0.185 |      0.330 |       35 |       29 |      0 |           31 |           19 |       0.503 | True           |
| Granite-3.3-8B | Qwen2.5-7B     |      -0.111 |     -0.215 |     -0.025 |        0 |       64 |      0 |            0 |           53 |       0.000 | False          |
| Llama-3.1-8B   | Qwen2.5-7B     |      -0.190 |     -0.440 |      0.000 |        0 |       62 |      2 |            0 |           41 |       0.000 | False          |

Model pairs with a *significant* reversal: **2 / 6**. Kendall τ between harness pairs: mean 0.484, min -0.548; distinct winners: 2 (win share {'Gemma-2-9B': np.float64(0.422), 'Granite-3.3-8B': np.float64(0.0), 'Llama-3.1-8B': np.float64(0.0), 'Qwen2.5-7B': np.float64(0.578)}).

## 4. Disclosure levels → comparison reliability
Admissible comparison = model A under h vs model B under h', h and h' equal on the disclosed factors. VDR = chance two admissible comparisons point opposite ways (ambiguity caused by non-disclosure, 0 at full disclosure); *_bc = bias-corrected for question-sampling noise (2·est − bootstrap mean); MCR_cond = share contradicting the verdict implied by the disclosed setting; MCR = share contradicting the harness-averaged verdict (its floor at full disclosure = generalisation failure of a fully specified comparison); GAP = range of reportable score differences.
| level                       | disclosed                                       |   VDR |   MCR_cond |   MCR |   GAP |   VDR_bc |   MCR_bc |   VDR_boot_mean |   MCR_boot_mean |
|:----------------------------|:------------------------------------------------|------:|-----------:|------:|------:|---------:|---------:|----------------:|----------------:|
| L0 model only               | -                                               | 0.290 |      0.216 | 0.216 | 0.517 |    0.273 |    0.202 |           0.307 |           0.229 |
| L1 +retriever,top_k         | retriever,top_k                                 | 0.281 |      0.214 | 0.214 | 0.433 |    0.265 |    0.202 |           0.297 |           0.225 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker             | 0.266 |      0.210 | 0.212 | 0.294 |    0.264 |    0.206 |           0.267 |           0.217 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop | 0.000 |      0.000 | 0.221 | 0.000 |    0.000 |    0.228 |           0.000 |           0.214 |

### Shapley value of disclosing each factor (VDR reduction)
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| prompt     |               0.222 |             0.203 |            0.764 |
| top_k      |               0.016 |             0.004 |            0.055 |
| retriever  |               0.014 |             0.005 |            0.049 |
| reranker   |               0.013 |             0.005 |            0.045 |
| chunk_size |               0.013 |             0.003 |            0.044 |
| loop       |               0.012 |             0.002 |            0.043 |

### Greedy disclosure order
|   step | added      |   VDR |
|-------:|:-----------|------:|
|      0 | -          | 0.290 |
|      1 | prompt     | 0.088 |
|      2 | retriever  | 0.078 |
|      3 | reranker   | 0.064 |
|      4 | top_k      | 0.051 |
|      5 | loop       | 0.032 |
|      6 | chunk_size | 0.000 |

### Noise-aware version (margin = 0.070, median 95% CI half-width of a paired model difference)
| level                       | disclosed                                       |   VDR |   MCR_cond |   MCR |   GAP |   VDR_bc |   MCR_bc |   VDR_boot_mean |   MCR_boot_mean |
|:----------------------------|:------------------------------------------------|------:|-----------:|------:|------:|---------:|---------:|----------------:|----------------:|
| L0 model only               | -                                               | 0.085 |      0.085 | 0.085 | 0.517 |    0.079 |    0.076 |           0.091 |           0.094 |
| L1 +retriever,top_k         | retriever,top_k                                 | 0.081 |      0.082 | 0.082 | 0.433 |    0.075 |    0.071 |           0.087 |           0.092 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker             | 0.074 |      0.076 | 0.079 | 0.294 |    0.067 |    0.069 |           0.080 |           0.090 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop | 0.000 |      0.000 | 0.086 | 0.000 |    0.000 |    0.078 |           0.000 |           0.093 |

### Shapley value, noise-aware
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| prompt     |               0.078 |             0.084 |            0.921 |
| top_k      |               0.003 |             0.004 |            0.032 |
| loop       |               0.002 |             0.002 |            0.019 |
| chunk_size |               0.001 |             0.001 |            0.014 |
| reranker   |               0.001 |            -0.000 |            0.008 |
| retriever  |               0.001 |             0.000 |            0.006 |

## 5. Factor ANOVA on cell means (type II)
|                        |   sum_sq |   df |         F |      PR(>F) |   share_SS |
|:-----------------------|---------:|-----:|----------:|------------:|-----------:|
| C(model)               | 1.226    |    3 | 409.9     |   1.541e-91 |  0.3945    |
| C(model):C(prompt)     | 1.084    |    3 | 362.3     |   1.944e-86 |  0.3487    |
| C(prompt)              | 0.4184   |    1 | 419.7     |   1.32e-53  |  0.1347    |
| Residual               | 0.2273   |  228 | nan       | nan         |  0.07314   |
| C(chunk_size)          | 0.0428   |    1 |  42.93    |   3.733e-10 |  0.01377   |
| C(model):C(chunk_size) | 0.02554  |    3 |   8.538   |   2.134e-05 |  0.008217  |
| C(retriever)           | 0.02288  |    1 |  22.95    |   2.999e-06 |  0.007362  |
| C(reranker)            | 0.01642  |    1 |  16.47    |   6.804e-05 |  0.005283  |
| C(model):C(top_k)      | 0.01598  |    3 |   5.343   |   0.001419  |  0.005142  |
| C(model):C(loop)       | 0.01026  |    3 |   3.43    |   0.01784   |  0.003301  |
| C(loop)                | 0.007877 |    1 |   7.901   |   0.005371  |  0.002535  |
| C(model):C(retriever)  | 0.005634 |    3 |   1.884   |   0.1331    |  0.001813  |
| C(top_k)               | 0.004472 |    1 |   4.486   |   0.03525   |  0.001439  |
| C(model):C(reranker)   | 0.000223 |    3 |   0.07458 |   0.9736    |  7.178e-05 |

## 6. Harness distance vs. instability
|   distance |   n_pairs |   mean_abs_score_change |   pair_flip_prob |
|-----------:|----------:|------------------------:|-----------------:|
|      1.000 |   192.000 |                   0.047 |            0.108 |
|      2.000 |   480.000 |                   0.070 |            0.181 |
|      3.000 |   640.000 |                   0.087 |            0.248 |
|      4.000 |   480.000 |                   0.103 |            0.314 |
|      5.000 |   192.000 |                   0.118 |            0.378 |
|      6.000 |    32.000 |                   0.131 |            0.443 |

## 7. Evaluation-layer choice (parser × metric)
| model          |   strict:em |   strict:f1 |   strict:acc |   tagged:em |   tagged:f1 |   tagged:acc |
|:---------------|------------:|------------:|-------------:|------------:|------------:|-------------:|
| Gemma-2-9B     |       0.362 |       0.469 |        0.667 |       0.645 |       0.651 |        0.654 |
| Granite-3.3-8B |       0.136 |       0.182 |        0.622 |       0.245 |       0.289 |        0.609 |
| Llama-3.1-8B   |       0.256 |       0.293 |        0.576 |       0.421 |       0.458 |        0.530 |
| Qwen2.5-7B     |       0.353 |       0.373 |        0.724 |       0.695 |       0.702 |        0.720 |

| score_a    | score_b    |   kendall_tau |
|:-----------|:-----------|--------------:|
| strict:em  | strict:f1  |         1.000 |
| strict:em  | strict:acc |         0.333 |
| strict:em  | tagged:em  |         0.667 |
| strict:em  | tagged:f1  |         0.667 |
| strict:em  | tagged:acc |         0.333 |
| strict:f1  | strict:acc |         0.333 |
| strict:f1  | tagged:em  |         0.667 |
| strict:f1  | tagged:f1  |         0.667 |
| strict:f1  | tagged:acc |         0.333 |
| strict:acc | tagged:em  |         0.667 |
| strict:acc | tagged:f1  |         0.667 |
| strict:acc | tagged:acc |         1.000 |
| tagged:em  | tagged:f1  |         1.000 |
| tagged:em  | tagged:acc |         0.667 |
| tagged:f1  | tagged:acc |         0.667 |

## 8. Retrieval diagnostics (gold-title recall of shown context)
| retriever   |   chunk_size | reranker      |   top_k |   gold_recall |   n_ctx_words |
|:------------|-------------:|:--------------|--------:|--------------:|--------------:|
| bm25        |          128 | cross-encoder |       3 |         0.465 |       503.939 |
| bm25        |          128 | cross-encoder |      10 |         0.654 |      1538.966 |
| bm25        |          128 | none          |       3 |         0.522 |       507.048 |
| bm25        |          128 | none          |      10 |         0.742 |      1546.849 |
| bm25        |          512 | cross-encoder |       3 |         0.414 |      1549.267 |
| bm25        |          512 | cross-encoder |      10 |         0.428 |      1682.015 |
| bm25        |          512 | none          |       3 |         0.537 |      1577.683 |
| bm25        |          512 | none          |      10 |         0.541 |      1654.995 |
| dense       |          128 | cross-encoder |       3 |         0.473 |       503.194 |
| dense       |          128 | cross-encoder |      10 |         0.614 |      1534.713 |
| dense       |          128 | none          |       3 |         0.460 |       477.086 |
| dense       |          128 | none          |      10 |         0.645 |      1496.283 |
| dense       |          512 | cross-encoder |       3 |         0.402 |      1552.701 |
| dense       |          512 | cross-encoder |      10 |         0.404 |      1693.635 |
| dense       |          512 | none          |       3 |         0.397 |      1538.531 |
| dense       |          512 | none          |      10 |         0.412 |      1674.825 |

## 9. Evaluation layer as harness factors (parser × metric added)
4 models × 384 harnesses (run × parser × metric). share MV 0.168, HV 0.698, M×H 0.134; HV̄/MV̄ 2.75; significant-reversal pairs 4/6; Kendall τ mean 0.486; distinct winners 3.

| model_a        | model_b        |   mean_diff |   min_diff |   max_diff |   a_wins |   b_wins |   sig_a_wins |   sig_b_wins |   flip_rate | sig_reversal   |
|:---------------|:---------------|------------:|-----------:|-----------:|---------:|---------:|-------------:|-------------:|------------:|:---------------|
| Gemma-2-9B     | Granite-3.3-8B |       0.228 |     -0.145 |      0.495 |      304 |       65 |          275 |           23 |       0.269 | True           |
| Gemma-2-9B     | Llama-3.1-8B   |       0.153 |     -0.020 |      0.400 |      366 |        3 |          296 |            0 |       0.015 | False          |
| Gemma-2-9B     | Qwen2.5-7B     |      -0.020 |     -0.210 |      0.325 |      186 |      177 |           27 |          115 |       0.448 | True           |
| Granite-3.3-8B | Llama-3.1-8B   |      -0.075 |     -0.350 |      0.330 |      103 |      248 |           92 |          212 |       0.347 | True           |
| Granite-3.3-8B | Qwen2.5-7B     |      -0.247 |     -0.570 |      0.022 |       27 |      325 |            9 |          294 |       0.119 | True           |
| Llama-3.1-8B   | Qwen2.5-7B     |      -0.172 |     -0.450 |      0.000 |        0 |      348 |            0 |          310 |       0.000 | False          |

### Disclosure levels
| level                       | disclosed                                                     |   VDR |   MCR_cond |   MCR |   GAP |   VDR_bc |   MCR_bc |
|:----------------------------|:--------------------------------------------------------------|------:|-----------:|------:|------:|---------:|---------:|
| L0 model only               | -                                                             | 0.362 |      0.263 | 0.263 | 1.513 |    0.358 |    0.260 |
| L1 +retriever,top_k         | retriever,top_k                                               | 0.359 |      0.262 | 0.262 | 1.469 |    0.354 |    0.259 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker                           | 0.351 |      0.255 | 0.257 | 1.410 |    0.349 |    0.255 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop               | 0.227 |      0.184 | 0.239 | 0.741 |    0.220 |    0.245 |
| L4 +parser,metric           | retriever,top_k,chunk_size,reranker,prompt,loop,parser,metric | 0.000 |      0.000 | 0.167 | 0.000 |    0.000 |    0.178 |
| E1 metric                   | metric                                                        | 0.328 |      0.243 | 0.256 | 0.997 |    0.324 |    0.254 |
| E2 parser,metric            | parser,metric                                                 | 0.262 |      0.204 | 0.230 | 0.735 |    0.258 |    0.228 |
| E3 +prompt                  | parser,metric,prompt                                          | 0.074 |      0.049 | 0.168 | 0.272 |    0.060 |    0.172 |

### Noise-aware (margin 0.068)
| level                       | disclosed                                                     |   VDR |   MCR_cond |   MCR |   GAP |
|:----------------------------|:--------------------------------------------------------------|------:|-----------:|------:|------:|
| L0 model only               | -                                                             | 0.217 |      0.183 | 0.183 | 1.513 |
| L1 +retriever,top_k         | retriever,top_k                                               | 0.215 |      0.181 | 0.181 | 1.469 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker                           | 0.211 |      0.180 | 0.178 | 1.410 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop               | 0.157 |      0.141 | 0.143 | 0.741 |
| L4 +parser,metric           | retriever,top_k,chunk_size,reranker,prompt,loop,parser,metric | 0.000 |      0.000 | 0.048 | 0.000 |
| E1 metric                   | metric                                                        | 0.185 |      0.157 | 0.168 | 0.997 |
| E2 parser,metric            | parser,metric                                                 | 0.110 |      0.111 | 0.133 | 0.735 |
| E3 +prompt                  | parser,metric,prompt                                          | 0.001 |      0.002 | 0.056 | 0.272 |

### Shapley (VDR reduction)
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| prompt     |               0.151 |             0.090 |            0.417 |
| metric     |               0.089 |             0.033 |            0.245 |
| parser     |               0.072 |             0.038 |            0.199 |
| chunk_size |               0.011 |             0.002 |            0.032 |
| top_k      |               0.011 |             0.001 |            0.031 |
| retriever  |               0.010 |             0.001 |            0.027 |
| reranker   |               0.009 |             0.001 |            0.026 |
| loop       |               0.009 |             0.001 |            0.024 |

### Shapley, noise-aware
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| prompt     |               0.085 |             0.060 |            0.390 |
| parser     |               0.068 |             0.048 |            0.313 |
| metric     |               0.060 |             0.032 |            0.276 |
| chunk_size |               0.001 |             0.002 |            0.007 |
| top_k      |               0.001 |             0.002 |            0.007 |
| reranker   |               0.001 |             0.001 |            0.003 |
| loop       |               0.001 |             0.001 |            0.003 |
| retriever  |               0.000 |             0.001 |            0.002 |

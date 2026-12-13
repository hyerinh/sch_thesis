# Harness analysis: `gpu_multihoprag`
score = `tagged:acc` · 4 models × 64 harnesses × 200 questions · varying factors: retriever, chunk_size, top_k, reranker, prompt, loop

## 1. Per-model score range across harnesses
| model          |   mean |   min |   max |   range |
|:---------------|-------:|------:|------:|--------:|
| Gemma-2-2B     |  0.625 | 0.480 | 0.755 |   0.275 |
| Granite-3.3-2B |  0.601 | 0.510 | 0.690 |   0.180 |
| Llama-3.2-3B   |  0.539 | 0.400 | 0.675 |   0.275 |
| Phi-4-mini     |  0.674 | 0.570 | 0.775 |   0.205 |

## 2. Variance decomposition (Zhang et al. 2026, Eq. 1)
| component | value | 95% CI |
|---|---|---|
| share MV (model) | 0.308 | [0.172, 0.409] |
| share HV (harness) | 0.545 | [0.414, 0.645] |
| share M×H (interaction) | 0.147 | |
| HV̄ / MV̄ | 1.52 | [1.02, 2.29] |
| partial η² (M×H) | 0.015 | F=3.07, p=6.6e-41 |

## 3. Pairwise reversals (paired bootstrap per harness)
| model_a        | model_b        |   mean_diff |   min_diff |   max_diff |   a_wins |   b_wins |   ties |   sig_a_wins |   sig_b_wins |   flip_rate | sig_reversal   |
|:---------------|:---------------|------------:|-----------:|-----------:|---------:|---------:|-------:|-------------:|-------------:|------------:|:---------------|
| Gemma-2-2B     | Granite-3.3-2B |       0.024 |     -0.155 |      0.125 |       39 |       24 |      1 |           23 |            6 |       0.464 | True           |
| Gemma-2-2B     | Llama-3.2-3B   |       0.085 |      0.015 |      0.145 |       64 |        0 |      0 |           40 |            0 |       0.000 | False          |
| Gemma-2-2B     | Phi-4-mini     |      -0.049 |     -0.170 |      0.040 |       13 |       49 |      2 |            0 |           22 |       0.316 | False          |
| Granite-3.3-2B | Llama-3.2-3B   |       0.062 |     -0.070 |      0.210 |       54 |       10 |      0 |           23 |            0 |       0.268 | False          |
| Granite-3.3-2B | Phi-4-mini     |      -0.073 |     -0.125 |      0.005 |        1 |       63 |      0 |            0 |           34 |       0.031 | False          |
| Llama-3.2-3B   | Phi-4-mini     |      -0.135 |     -0.270 |     -0.035 |        0 |       64 |      0 |            0 |           59 |       0.000 | False          |

Model pairs with a *significant* reversal: **1 / 6**. Kendall τ between harness pairs: mean 0.629, min -0.333; distinct winners: 3 (win share {'Gemma-2-2B': np.float64(0.234), 'Granite-3.3-2B': np.float64(0.016), 'Llama-3.2-3B': np.float64(0.0), 'Phi-4-mini': np.float64(0.75)}).

## 4. Disclosure levels → comparison reliability
Admissible comparison = model A under h vs model B under h', h and h' equal on the disclosed factors. VDR = chance two admissible comparisons point opposite ways (ambiguity caused by non-disclosure, 0 at full disclosure); *_bc = bias-corrected for question-sampling noise (2·est − bootstrap mean); MCR_cond = share contradicting the verdict implied by the disclosed setting; MCR = share contradicting the harness-averaged verdict (its floor at full disclosure = generalisation failure of a fully specified comparison); GAP = range of reportable score differences.
| level                       | disclosed                                       |   VDR |   MCR_cond |   MCR |   GAP |   VDR_bc |   MCR_bc |   VDR_boot_mean |   MCR_boot_mean |
|:----------------------------|:------------------------------------------------|------:|-----------:|------:|------:|---------:|---------:|----------------:|----------------:|
| L0 model only               | -                                               | 0.353 |      0.261 | 0.261 | 0.468 |    0.347 |    0.252 |           0.360 |           0.270 |
| L1 +retriever,top_k         | retriever,top_k                                 | 0.343 |      0.255 | 0.255 | 0.401 |    0.335 |    0.243 |           0.351 |           0.267 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker             | 0.307 |      0.242 | 0.242 | 0.267 |    0.296 |    0.224 |           0.319 |           0.260 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop | 0.000 |      0.000 | 0.125 | 0.000 |    0.000 |    0.096 |           0.000 |           0.154 |

### Shapley value of disclosing each factor (VDR reduction)
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| prompt     |               0.224 |             0.181 |            0.634 |
| chunk_size |               0.049 |             0.013 |            0.138 |
| retriever  |               0.026 |             0.005 |            0.073 |
| reranker   |               0.024 |             0.010 |            0.068 |
| top_k      |               0.019 |             0.005 |            0.055 |
| loop       |               0.011 |             0.003 |            0.032 |

### Greedy disclosure order
|   step | added      |   VDR |
|-------:|:-----------|------:|
|      0 | -          | 0.353 |
|      1 | prompt     | 0.172 |
|      2 | chunk_size | 0.125 |
|      3 | top_k      | 0.104 |
|      4 | retriever  | 0.083 |
|      5 | reranker   | 0.035 |
|      6 | loop       | 0.000 |

### Noise-aware version (margin = 0.071, median 95% CI half-width of a paired model difference)
| level                       | disclosed                                       |   VDR |   MCR_cond |   MCR |   GAP |   VDR_bc |   MCR_bc |   VDR_boot_mean |   MCR_boot_mean |
|:----------------------------|:------------------------------------------------|------:|-----------:|------:|------:|---------:|---------:|----------------:|----------------:|
| L0 model only               | -                                               | 0.090 |      0.101 | 0.101 | 0.468 |    0.082 |    0.090 |           0.098 |           0.113 |
| L1 +retriever,top_k         | retriever,top_k                                 | 0.088 |      0.100 | 0.100 | 0.401 |    0.082 |    0.090 |           0.093 |           0.110 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker             | 0.089 |      0.099 | 0.100 | 0.267 |    0.094 |    0.098 |           0.083 |           0.101 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop | 0.000 |      0.000 | 0.016 | 0.000 |    0.000 |    0.002 |           0.000 |           0.029 |

### Shapley value, noise-aware
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| prompt     |               0.085 |             0.083 |            0.945 |
| retriever  |               0.003 |             0.003 |            0.033 |
| loop       |               0.001 |             0.001 |            0.016 |
| chunk_size |               0.001 |             0.001 |            0.014 |
| top_k      |              -0.000 |            -0.001 |           -0.003 |
| reranker   |              -0.000 |            -0.002 |           -0.005 |

## 5. Factor ANOVA on cell means (type II)
|                        |    sum_sq |   df |        F |      PR(>F) |   share_SS |
|:-----------------------|----------:|-----:|---------:|------------:|-----------:|
| C(prompt)              | 0.8367    |    1 | 913.8    |   1.02e-81  |  0.4292    |
| C(model)               | 0.6004    |    3 | 218.6    |   8.687e-67 |  0.308     |
| Residual               | 0.2087    |  228 | nan      | nan         |  0.1071    |
| C(model):C(prompt)     | 0.139     |    3 |  50.61   |   4.15e-25  |  0.07131   |
| C(chunk_size)          | 0.07893   |    1 |  86.21   |   1.32e-17  |  0.04049   |
| C(retriever)           | 0.04397   |    1 |  48.02   |   4.268e-11 |  0.02255   |
| C(reranker)            | 0.01714   |    1 |  18.73   |   2.259e-05 |  0.008795  |
| C(model):C(loop)       | 0.01007   |    3 |   3.667  |   0.01306   |  0.005166  |
| C(model):C(top_k)      | 0.007803  |    3 |   2.841  |   0.03869   |  0.004003  |
| C(model):C(retriever)  | 0.003196  |    3 |   1.163  |   0.3245    |  0.001639  |
| C(model):C(chunk_size) | 0.001665  |    3 |   0.6062 |   0.6116    |  0.0008542 |
| C(model):C(reranker)   | 0.001512  |    3 |   0.5505 |   0.6483    |  0.0007756 |
| C(top_k)               | 0.0001806 |    1 |   0.1972 |   0.6574    |  9.263e-05 |
| C(loop)                | 0.0001337 |    1 |   0.146  |   0.7027    |  6.858e-05 |

## 6. Harness distance vs. instability
|   distance |   n_pairs |   mean_abs_score_change |   pair_flip_prob |
|-----------:|----------:|------------------------:|-----------------:|
|      1.000 |   192.000 |                   0.045 |            0.116 |
|      2.000 |   480.000 |                   0.066 |            0.158 |
|      3.000 |   640.000 |                   0.081 |            0.184 |
|      4.000 |   480.000 |                   0.095 |            0.203 |
|      5.000 |   192.000 |                   0.107 |            0.218 |
|      6.000 |    32.000 |                   0.118 |            0.224 |

## 7. Evaluation-layer choice (parser × metric)
| model          |   strict:em |   strict:f1 |   strict:acc |   tagged:em |   tagged:f1 |   tagged:acc |
|:---------------|------------:|------------:|-------------:|------------:|------------:|-------------:|
| Gemma-2-2B     |       0.352 |       0.400 |        0.632 |       0.615 |       0.621 |        0.625 |
| Granite-3.3-2B |       0.151 |       0.195 |        0.615 |       0.268 |       0.323 |        0.601 |
| Llama-3.2-3B   |       0.224 |       0.259 |        0.573 |       0.406 |       0.445 |        0.539 |
| Phi-4-mini     |       0.153 |       0.222 |        0.704 |       0.311 |       0.366 |        0.674 |

| score_a    | score_b    |   kendall_tau |
|:-----------|:-----------|--------------:|
| strict:em  | strict:f1  |         1.000 |
| strict:em  | strict:acc |         0.000 |
| strict:em  | tagged:em  |         1.000 |
| strict:em  | tagged:f1  |         1.000 |
| strict:em  | tagged:acc |         0.000 |
| strict:f1  | strict:acc |         0.000 |
| strict:f1  | tagged:em  |         1.000 |
| strict:f1  | tagged:f1  |         1.000 |
| strict:f1  | tagged:acc |         0.000 |
| strict:acc | tagged:em  |         0.000 |
| strict:acc | tagged:f1  |         0.000 |
| strict:acc | tagged:acc |         1.000 |
| tagged:em  | tagged:f1  |         1.000 |
| tagged:em  | tagged:acc |         0.000 |
| tagged:f1  | tagged:acc |         0.000 |

## 8. Retrieval diagnostics (gold-title recall of shown context)
| retriever   |   chunk_size | reranker      |   top_k |   gold_recall |   n_ctx_words |
|:------------|-------------:|:--------------|--------:|--------------:|--------------:|
| bm25        |          128 | cross-encoder |       3 |         0.465 |       504.054 |
| bm25        |          128 | cross-encoder |      10 |         0.652 |      1544.144 |
| bm25        |          128 | none          |       3 |         0.521 |       509.284 |
| bm25        |          128 | none          |      10 |         0.744 |      1548.043 |
| bm25        |          512 | cross-encoder |       3 |         0.416 |      1552.001 |
| bm25        |          512 | cross-encoder |      10 |         0.428 |      1682.015 |
| bm25        |          512 | none          |       3 |         0.538 |      1578.432 |
| bm25        |          512 | none          |      10 |         0.541 |      1654.995 |
| dense       |          128 | cross-encoder |       3 |         0.473 |       496.863 |
| dense       |          128 | cross-encoder |      10 |         0.618 |      1539.689 |
| dense       |          128 | none          |       3 |         0.461 |       481.281 |
| dense       |          128 | none          |      10 |         0.648 |      1506.680 |
| dense       |          512 | cross-encoder |       3 |         0.406 |      1552.009 |
| dense       |          512 | cross-encoder |      10 |         0.404 |      1693.635 |
| dense       |          512 | none          |       3 |         0.394 |      1538.946 |
| dense       |          512 | none          |      10 |         0.412 |      1674.825 |

## 9. Evaluation layer as harness factors (parser × metric added)
4 models × 384 harnesses (run × parser × metric). share MV 0.088, HV 0.793, M×H 0.119; HV̄/MV̄ 4.41; significant-reversal pairs 5/6; Kendall τ mean 0.322; distinct winners 3.

| model_a        | model_b        |   mean_diff |   min_diff |   max_diff |   a_wins |   b_wins |   sig_a_wins |   sig_b_wins |   flip_rate | sig_reversal   |
|:---------------|:---------------|------------:|-----------:|-----------:|---------:|---------:|-------------:|-------------:|------------:|:---------------|
| Gemma-2-2B     | Granite-3.3-2B |       0.182 |     -0.155 |      0.475 |      312 |       49 |          263 |           15 |       0.208 | True           |
| Gemma-2-2B     | Llama-3.2-3B   |       0.133 |     -0.025 |      0.300 |      359 |        3 |          290 |            0 |       0.015 | False          |
| Gemma-2-2B     | Phi-4-mini     |       0.136 |     -0.225 |      0.430 |      251 |      110 |          202 |           52 |       0.375 | True           |
| Granite-3.3-2B | Llama-3.2-3B   |      -0.049 |     -0.255 |      0.210 |      140 |      212 |           68 |          161 |       0.404 | True           |
| Granite-3.3-2B | Phi-4-mini     |      -0.046 |     -0.155 |      0.090 |       57 |      296 |           36 |          193 |       0.229 | True           |
| Llama-3.2-3B   | Phi-4-mini     |       0.003 |     -0.270 |      0.205 |      177 |      176 |          142 |          150 |       0.424 | True           |

### Disclosure levels
| level                       | disclosed                                                     |   VDR |   MCR_cond |   MCR |   GAP |   VDR_bc |   MCR_bc |
|:----------------------------|:--------------------------------------------------------------|------:|-----------:|------:|------:|---------:|---------:|
| L0 model only               | -                                                             | 0.430 |      0.343 | 0.343 | 1.450 |    0.427 |    0.333 |
| L1 +retriever,top_k         | retriever,top_k                                               | 0.429 |      0.349 | 0.343 | 1.415 |    0.427 |    0.333 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker                           | 0.427 |      0.348 | 0.342 | 1.349 |    0.426 |    0.333 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop               | 0.360 |      0.310 | 0.324 | 0.823 |    0.360 |    0.316 |
| L4 +parser,metric           | retriever,top_k,chunk_size,reranker,prompt,loop,parser,metric | 0.000 |      0.000 | 0.232 | 0.000 |    0.000 |    0.233 |
| E1 metric                   | metric                                                        | 0.343 |      0.244 | 0.334 | 0.853 |    0.338 |    0.332 |
| E2 parser,metric            | parser,metric                                                 | 0.273 |      0.212 | 0.303 | 0.635 |    0.266 |    0.301 |
| E3 +prompt                  | parser,metric,prompt                                          | 0.104 |      0.084 | 0.235 | 0.225 |    0.090 |    0.232 |

### Noise-aware (margin 0.066)
| level                       | disclosed                                                     |   VDR |   MCR_cond |   MCR |   GAP |
|:----------------------------|:--------------------------------------------------------------|------:|-----------:|------:|------:|
| L0 model only               | -                                                             | 0.305 |      0.284 | 0.284 | 1.450 |
| L1 +retriever,top_k         | retriever,top_k                                               | 0.304 |      0.288 | 0.283 | 1.415 |
| L2 +chunking,rerank,context | retriever,top_k,chunk_size,reranker                           | 0.306 |      0.286 | 0.283 | 1.349 |
| L3 +prompt,loop (full)      | retriever,top_k,chunk_size,reranker,prompt,loop               | 0.237 |      0.235 | 0.250 | 0.823 |
| L4 +parser,metric           | retriever,top_k,chunk_size,reranker,prompt,loop,parser,metric | 0.000 |      0.000 | 0.118 | 0.000 |
| E1 metric                   | metric                                                        | 0.197 |      0.167 | 0.247 | 0.853 |
| E2 parser,metric            | parser,metric                                                 | 0.122 |      0.128 | 0.208 | 0.635 |
| E3 +prompt                  | parser,metric,prompt                                          | 0.006 |      0.015 | 0.122 | 0.225 |

### Shapley (VDR reduction)
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| metric     |               0.180 |             0.086 |            0.419 |
| prompt     |               0.128 |             0.061 |            0.299 |
| parser     |               0.067 |             0.029 |            0.157 |
| chunk_size |               0.023 |             0.001 |            0.054 |
| retriever  |               0.009 |            -0.000 |            0.021 |
| top_k      |               0.008 |             0.001 |            0.020 |
| reranker   |               0.008 |             0.000 |            0.018 |
| loop       |               0.005 |             0.000 |            0.013 |

### Shapley, noise-aware
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| metric     |               0.145 |             0.108 |            0.476 |
| prompt     |               0.092 |             0.064 |            0.302 |
| parser     |               0.064 |             0.041 |            0.211 |
| retriever  |               0.001 |             0.000 |            0.004 |
| chunk_size |               0.001 |            -0.001 |            0.004 |
| top_k      |               0.001 |             0.000 |            0.002 |
| loop       |               0.000 |             0.000 |            0.001 |
| reranker   |               0.000 |            -0.001 |            0.000 |

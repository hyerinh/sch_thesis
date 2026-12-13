# Engine comparison: gpu_hotpotqa_all (main) vs gpu_noise_all (rerun)
10 models x 8 harnesses x 200 questions; score tagged:acc

## Model means per engine
| model          |   main |   rerun |   diff |   mean_abs_cell_change |   max_abs_cell_change |
|:---------------|-------:|--------:|-------:|-----------------------:|----------------------:|
| Gemma-2-2B     |  0.426 |   0.427 |  0.001 |                  0.002 |                 0.005 |
| Gemma-2-9B     |  0.53  |   0.53  |  0     |                  0.003 |                 0.01  |
| Granite-3.3-2B |  0.466 |   0.466 |  0     |                  0     |                 0     |
| Granite-3.3-8B |  0.528 |   0.528 |  0     |                  0     |                 0     |
| Llama-3.1-8B   |  0.516 |   0.516 | -0.001 |                  0.001 |                 0.005 |
| Llama-3.2-3B   |  0.448 |   0.446 | -0.003 |                  0.003 |                 0.01  |
| Phi-4-mini     |  0.456 |   0.457 |  0.001 |                  0.003 |                 0.01  |
| Qwen2.5-1.5B   |  0.296 |   0.293 | -0.003 |                  0.005 |                 0.015 |
| Qwen2.5-3B     |  0.402 |   0.399 | -0.003 |                  0.003 |                 0.01  |
| Qwen2.5-7B     |  0.46  |   0.469 |  0.009 |                  0.009 |                 0.025 |

## Output / decision agreement per model and prompt
| model          |   ('same_output', 'minimal') |   ('same_output', 'reasoning') |   ('same_decision', 'minimal') |   ('same_decision', 'reasoning') |
|:---------------|-----------------------------:|-------------------------------:|-------------------------------:|---------------------------------:|
| Gemma-2-2B     |                        1     |                          0.859 |                              1 |                            0.991 |
| Gemma-2-9B     |                        1     |                          0.88  |                              1 |                            0.995 |
| Granite-3.3-2B |                        1     |                          0.989 |                              1 |                            1     |
| Granite-3.3-8B |                        0.995 |                          0.982 |                              1 |                            1     |
| Llama-3.1-8B   |                        0.998 |                          0.956 |                              1 |                            0.996 |
| Llama-3.2-3B   |                        0.999 |                          0.601 |                              1 |                            0.968 |
| Phi-4-mini     |                        0.995 |                          0.782 |                              1 |                            0.988 |
| Qwen2.5-1.5B   |                        0.999 |                          0.399 |                              1 |                            0.928 |
| Qwen2.5-3B     |                        0.994 |                          0.588 |                              1 |                            0.961 |
| Qwen2.5-7B     |                        0.998 |                          0.76  |                              1 |                            0.972 |

## Pair order: same harness, engine swapped
| model_a        | model_b        |   mean_diff_main |   mean_diff_rerun |   flip_rate_same_harness | overall_order_flip   |
|:---------------|:---------------|-----------------:|------------------:|-------------------------:|:---------------------|
| Gemma-2-2B     | Gemma-2-9B     |           -0.104 |            -0.103 |                    0     | False                |
| Gemma-2-2B     | Granite-3.3-2B |           -0.04  |            -0.039 |                    0     | False                |
| Gemma-2-2B     | Granite-3.3-8B |           -0.102 |            -0.101 |                    0     | False                |
| Gemma-2-2B     | Llama-3.1-8B   |           -0.09  |            -0.089 |                    0     | False                |
| Gemma-2-2B     | Llama-3.2-3B   |           -0.022 |            -0.019 |                    0     | False                |
| Gemma-2-2B     | Phi-4-mini     |           -0.029 |            -0.03  |                    0     | False                |
| Gemma-2-2B     | Qwen2.5-1.5B   |            0.131 |             0.134 |                    0     | False                |
| Gemma-2-2B     | Qwen2.5-3B     |            0.024 |             0.028 |                    0     | False                |
| Gemma-2-2B     | Qwen2.5-7B     |           -0.034 |            -0.042 |                    0     | False                |
| Gemma-2-9B     | Granite-3.3-2B |            0.064 |             0.064 |                    0     | False                |
| Gemma-2-9B     | Granite-3.3-8B |            0.002 |             0.002 |                    0     | False                |
| Gemma-2-9B     | Llama-3.1-8B   |            0.014 |             0.014 |                    0     | False                |
| Gemma-2-9B     | Llama-3.2-3B   |            0.082 |             0.084 |                    0     | False                |
| Gemma-2-9B     | Phi-4-mini     |            0.074 |             0.073 |                    0     | False                |
| Gemma-2-9B     | Qwen2.5-1.5B   |            0.234 |             0.237 |                    0     | False                |
| Gemma-2-9B     | Qwen2.5-3B     |            0.128 |             0.131 |                    0     | False                |
| Gemma-2-9B     | Qwen2.5-7B     |            0.07  |             0.061 |                    0     | False                |
| Granite-3.3-2B | Granite-3.3-8B |           -0.062 |            -0.062 |                    0     | False                |
| Granite-3.3-2B | Llama-3.1-8B   |           -0.05  |            -0.049 |                    0     | False                |
| Granite-3.3-2B | Llama-3.2-3B   |            0.018 |             0.021 |                    0     | False                |
| Granite-3.3-2B | Phi-4-mini     |            0.011 |             0.009 |                    0     | False                |
| Granite-3.3-2B | Qwen2.5-1.5B   |            0.171 |             0.173 |                    0     | False                |
| Granite-3.3-2B | Qwen2.5-3B     |            0.064 |             0.068 |                    0     | False                |
| Granite-3.3-2B | Qwen2.5-7B     |            0.006 |            -0.003 |                    0.25  | True                 |
| Granite-3.3-8B | Llama-3.1-8B   |            0.012 |             0.013 |                    0     | False                |
| Granite-3.3-8B | Llama-3.2-3B   |            0.08  |             0.083 |                    0     | False                |
| Granite-3.3-8B | Phi-4-mini     |            0.073 |             0.071 |                    0     | False                |
| Granite-3.3-8B | Qwen2.5-1.5B   |            0.233 |             0.235 |                    0     | False                |
| Granite-3.3-8B | Qwen2.5-3B     |            0.126 |             0.129 |                    0     | False                |
| Granite-3.3-8B | Qwen2.5-7B     |            0.068 |             0.059 |                    0     | False                |
| Llama-3.1-8B   | Llama-3.2-3B   |            0.068 |             0.07  |                    0     | False                |
| Llama-3.1-8B   | Phi-4-mini     |            0.061 |             0.059 |                    0     | False                |
| Llama-3.1-8B   | Qwen2.5-1.5B   |            0.221 |             0.223 |                    0     | False                |
| Llama-3.1-8B   | Qwen2.5-3B     |            0.114 |             0.117 |                    0     | False                |
| Llama-3.1-8B   | Qwen2.5-7B     |            0.056 |             0.047 |                    0     | False                |
| Llama-3.2-3B   | Phi-4-mini     |           -0.008 |            -0.011 |                    0.125 | False                |
| Llama-3.2-3B   | Qwen2.5-1.5B   |            0.152 |             0.152 |                    0     | False                |
| Llama-3.2-3B   | Qwen2.5-3B     |            0.046 |             0.047 |                    0     | False                |
| Llama-3.2-3B   | Qwen2.5-7B     |           -0.012 |            -0.023 |                    0     | False                |
| Phi-4-mini     | Qwen2.5-1.5B   |            0.16  |             0.164 |                    0     | False                |
| Phi-4-mini     | Qwen2.5-3B     |            0.054 |             0.058 |                    0     | False                |
| Phi-4-mini     | Qwen2.5-7B     |           -0.004 |            -0.012 |                    0     | False                |
| Qwen2.5-1.5B   | Qwen2.5-3B     |           -0.106 |            -0.106 |                    0     | False                |
| Qwen2.5-1.5B   | Qwen2.5-7B     |           -0.164 |            -0.176 |                    0     | False                |
| Qwen2.5-3B     | Qwen2.5-7B     |           -0.058 |            -0.07  |                    0     | False                |

mean flip rate 0.008; pairs whose harness-averaged order flips: 1/45

## Engine as a harness factor (7 factors, 128 harnesses)
share MV 0.642, HV 0.209, MxH 0.149, HV/MV 0.45, partial eta2 0.017; significant-reversal pairs 0/45; margin 0.059

Shapley (raw):
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| top_k      |               0.111 |             0.063 |            0.447 |
| chunk_size |               0.096 |             0.052 |            0.385 |
| prompt     |               0.04  |             0.016 |            0.162 |
| engine     |               0.002 |             0     |            0.006 |

Shapley (noise-aware):
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| top_k      |               0.015 |             0.02  |            0.509 |
| chunk_size |               0.012 |             0.018 |            0.414 |
| prompt     |               0.002 |             0.003 |            0.073 |
| engine     |               0     |             0     |            0.004 |

Factor ANOVA:
|                        |   sum_sq |   df |        F |   PR(>F) |   share_SS |
|:-----------------------|---------:|-----:|---------:|---------:|-----------:|
| C(model)               |   0.7124 |    9 | 400.286  |   0      |     0.6421 |
| C(model):C(prompt)     |   0.127  |    9 |  71.3654 |   0      |     0.1145 |
| C(top_k)               |   0.1235 |    1 | 624.49   |   0      |     0.1113 |
| C(chunk_size)          |   0.1063 |    1 | 537.812  |   0      |     0.0959 |
| Residual               |   0.0218 |  110 | nan      | nan      |     0.0196 |
| C(model):C(top_k)      |   0.0093 |    9 |   5.2493 |   0      |     0.0084 |
| C(model):C(chunk_size) |   0.0082 |    9 |   4.5975 |   0      |     0.0074 |
| C(prompt)              |   0.0005 |    1 |   2.3903 |   0.125  |     0.0004 |
| C(model):C(engine)     |   0.0004 |    9 |   0.2266 |   0.9901 |     0.0004 |
| C(engine)              |   0      |    1 |   0.0071 |   0.9329 |     0      |

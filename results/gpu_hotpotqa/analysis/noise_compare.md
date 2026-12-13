# Engine comparison: gpu_hotpotqa (main) vs gpu_noise (rerun)
6 models x 8 harnesses x 200 questions; score tagged:acc

## Model means per engine
| model          |   main |   rerun |   diff |   mean_abs_cell_change |   max_abs_cell_change |
|:---------------|-------:|--------:|-------:|-----------------------:|----------------------:|
| Gemma-2-2B     |  0.426 |   0.427 |  0.001 |                  0.002 |                 0.005 |
| Granite-3.3-2B |  0.466 |   0.466 |  0     |                  0     |                 0     |
| Llama-3.2-3B   |  0.448 |   0.446 | -0.003 |                  0.003 |                 0.01  |
| Phi-4-mini     |  0.456 |   0.457 |  0.001 |                  0.003 |                 0.01  |
| Qwen2.5-1.5B   |  0.296 |   0.293 | -0.003 |                  0.005 |                 0.015 |
| Qwen2.5-3B     |  0.402 |   0.399 | -0.003 |                  0.003 |                 0.01  |

## Output / decision agreement per model and prompt
| model          |   ('same_output', 'minimal') |   ('same_output', 'reasoning') |   ('same_decision', 'minimal') |   ('same_decision', 'reasoning') |
|:---------------|-----------------------------:|-------------------------------:|-------------------------------:|---------------------------------:|
| Gemma-2-2B     |                        1     |                          0.859 |                              1 |                            0.991 |
| Granite-3.3-2B |                        1     |                          0.989 |                              1 |                            1     |
| Llama-3.2-3B   |                        0.999 |                          0.601 |                              1 |                            0.968 |
| Phi-4-mini     |                        0.995 |                          0.782 |                              1 |                            0.988 |
| Qwen2.5-1.5B   |                        0.999 |                          0.399 |                              1 |                            0.928 |
| Qwen2.5-3B     |                        0.994 |                          0.588 |                              1 |                            0.961 |

## Pair order: same harness, engine swapped
| model_a        | model_b        |   mean_diff_main |   mean_diff_rerun |   flip_rate_same_harness | overall_order_flip   |
|:---------------|:---------------|-----------------:|------------------:|-------------------------:|:---------------------|
| Gemma-2-2B     | Granite-3.3-2B |           -0.04  |            -0.039 |                    0     | False                |
| Gemma-2-2B     | Llama-3.2-3B   |           -0.022 |            -0.019 |                    0     | False                |
| Gemma-2-2B     | Phi-4-mini     |           -0.029 |            -0.03  |                    0     | False                |
| Gemma-2-2B     | Qwen2.5-1.5B   |            0.131 |             0.134 |                    0     | False                |
| Gemma-2-2B     | Qwen2.5-3B     |            0.024 |             0.028 |                    0     | False                |
| Granite-3.3-2B | Llama-3.2-3B   |            0.018 |             0.021 |                    0     | False                |
| Granite-3.3-2B | Phi-4-mini     |            0.011 |             0.009 |                    0     | False                |
| Granite-3.3-2B | Qwen2.5-1.5B   |            0.171 |             0.173 |                    0     | False                |
| Granite-3.3-2B | Qwen2.5-3B     |            0.064 |             0.068 |                    0     | False                |
| Llama-3.2-3B   | Phi-4-mini     |           -0.008 |            -0.011 |                    0.125 | False                |
| Llama-3.2-3B   | Qwen2.5-1.5B   |            0.152 |             0.152 |                    0     | False                |
| Llama-3.2-3B   | Qwen2.5-3B     |            0.046 |             0.047 |                    0     | False                |
| Phi-4-mini     | Qwen2.5-1.5B   |            0.16  |             0.164 |                    0     | False                |
| Phi-4-mini     | Qwen2.5-3B     |            0.054 |             0.058 |                    0     | False                |
| Qwen2.5-1.5B   | Qwen2.5-3B     |           -0.106 |            -0.106 |                    0     | False                |

mean flip rate 0.008; pairs whose harness-averaged order flips: 0/15

## Engine as a harness factor (7 factors, 128 harnesses)
share MV 0.536, HV 0.248, MxH 0.216, HV/MV 0.62, partial eta2 0.023; significant-reversal pairs 0/15; margin 0.060

Shapley (raw):
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| chunk_size |               0.142 |             0.067 |            0.46  |
| top_k      |               0.12  |             0.043 |            0.389 |
| prompt     |               0.046 |             0.025 |            0.149 |
| engine     |               0     |            -0.001 |            0.001 |

Shapley (noise-aware):
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| top_k      |               0.016 |             0.022 |            0.483 |
| chunk_size |               0.015 |             0.024 |            0.434 |
| prompt     |               0.003 |             0.005 |            0.082 |
| engine     |               0     |             0     |            0.001 |

Factor ANOVA:
|                        |   sum_sq |   df |        F |   PR(>F) |   share_SS |
|:-----------------------|---------:|-----:|---------:|---------:|-----------:|
| C(model)               |   0.3239 |    5 | 334.269  |   0      |     0.5362 |
| C(model):C(prompt)     |   0.1089 |    5 | 112.4    |   0      |     0.1803 |
| C(chunk_size)          |   0.0732 |    1 | 377.462  |   0      |     0.1211 |
| C(top_k)               |   0.0661 |    1 | 341.336  |   0      |     0.1095 |
| Residual               |   0.0128 |   66 | nan      | nan      |     0.0212 |
| C(prompt)              |   0.0083 |    1 |  42.5756 |   0      |     0.0137 |
| C(model):C(top_k)      |   0.0075 |    5 |   7.7304 |   0      |     0.0124 |
| C(model):C(chunk_size) |   0.0034 |    5 |   3.4594 |   0.0078 |     0.0055 |
| C(model):C(engine)     |   0.0001 |    5 |   0.0731 |   0.996  |     0.0001 |
| C(engine)              |   0      |    1 |   0.1344 |   0.7151 |     0      |

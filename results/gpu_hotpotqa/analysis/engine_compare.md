# Engine comparison: pilot_hotpotqa (llama.cpp-Q8) vs gpu_hotpotqa (vLLM-bf16)
6 models x 64 harnesses x 100 questions; score tagged:acc

## Model means per engine
| model          |   llama.cpp-Q8 |   vLLM-bf16 |   diff |   mean_abs_cell_change |   max_abs_cell_change |
|:---------------|---------------:|------------:|-------:|-----------------------:|----------------------:|
| Gemma-2-2B     |          0.414 |       0.412 | -0.001 |                  0.011 |                  0.04 |
| Granite-3.3-2B |          0.465 |       0.459 | -0.005 |                  0.016 |                  0.05 |
| Llama-3.2-3B   |          0.458 |       0.455 | -0.002 |                  0.018 |                  0.06 |
| Phi-4-mini     |          0.443 |       0.457 |  0.014 |                  0.03  |                  0.1  |
| Qwen2.5-1.5B   |          0.33  |       0.291 | -0.039 |                  0.048 |                  0.16 |
| Qwen2.5-3B     |          0.363 |       0.365 |  0.002 |                  0.022 |                  0.08 |

## Output / decision agreement per model and prompt
| model          |   ('same_output', 'minimal') |   ('same_output', 'reasoning') |   ('same_decision', 'minimal') |   ('same_decision', 'reasoning') |
|:---------------|-----------------------------:|-------------------------------:|-------------------------------:|---------------------------------:|
| Gemma-2-2B     |                        0.943 |                          0.527 |                          0.984 |                            0.965 |
| Granite-3.3-2B |                        0.854 |                          0.425 |                          0.975 |                            0.941 |
| Llama-3.2-3B   |                        0.868 |                          0.145 |                          0.978 |                            0.914 |
| Phi-4-mini     |                        0.649 |                          0.153 |                          0.893 |                            0.855 |
| Qwen2.5-1.5B   |                        0.737 |                          0     |                          0.926 |                            0.754 |
| Qwen2.5-3B     |                        0.795 |                          0.006 |                          0.931 |                            0.861 |

## Pair order: same harness, engine swapped
| model_a        | model_b        |   mean_diff_llama.cpp-Q8 |   mean_diff_vLLM-bf16 |   flip_rate_same_harness | overall_order_flip   |
|:---------------|:---------------|-------------------------:|----------------------:|-------------------------:|:---------------------|
| Gemma-2-2B     | Granite-3.3-2B |                   -0.051 |                -0.047 |                    0.016 | False                |
| Gemma-2-2B     | Llama-3.2-3B   |                   -0.044 |                -0.043 |                    0.047 | False                |
| Gemma-2-2B     | Phi-4-mini     |                   -0.029 |                -0.044 |                    0.219 | False                |
| Gemma-2-2B     | Qwen2.5-1.5B   |                    0.084 |                 0.121 |                    0.031 | False                |
| Gemma-2-2B     | Qwen2.5-3B     |                    0.051 |                 0.047 |                    0.078 | False                |
| Granite-3.3-2B | Llama-3.2-3B   |                    0.007 |                 0.004 |                    0.094 | False                |
| Granite-3.3-2B | Phi-4-mini     |                    0.022 |                 0.003 |                    0.312 | False                |
| Granite-3.3-2B | Qwen2.5-1.5B   |                    0.135 |                 0.168 |                    0     | False                |
| Granite-3.3-2B | Qwen2.5-3B     |                    0.101 |                 0.094 |                    0.031 | False                |
| Llama-3.2-3B   | Phi-4-mini     |                    0.015 |                -0.001 |                    0.188 | True                 |
| Llama-3.2-3B   | Qwen2.5-1.5B   |                    0.128 |                 0.164 |                    0     | False                |
| Llama-3.2-3B   | Qwen2.5-3B     |                    0.095 |                 0.09  |                    0.078 | False                |
| Phi-4-mini     | Qwen2.5-1.5B   |                    0.113 |                 0.165 |                    0     | False                |
| Phi-4-mini     | Qwen2.5-3B     |                    0.08  |                 0.091 |                    0.016 | False                |
| Qwen2.5-1.5B   | Qwen2.5-3B     |                   -0.033 |                -0.074 |                    0.062 | False                |

mean flip rate 0.078; pairs whose harness-averaged order flips: 1/15

## Engine as a harness factor (7 factors, 128 harnesses)
share MV 0.554, HV 0.176, MxH 0.271, HV/MV 0.54, partial eta2 0.021; significant-reversal pairs 3/15; margin 0.090

Shapley (raw):
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| prompt     |               0.059 |             0.035 |            0.244 |
| loop       |               0.04  |             0.014 |            0.166 |
| chunk_size |               0.039 |             0.013 |            0.161 |
| top_k      |               0.035 |             0.01  |            0.145 |
| reranker   |               0.035 |             0.01  |            0.144 |
| retriever  |               0.022 |             0.002 |            0.092 |
| engine     |               0.011 |             0.001 |            0.047 |

Shapley (noise-aware):
| factor     |   shapley_reduction |   alone_reduction |   share_of_total |
|:-----------|--------------------:|------------------:|-----------------:|
| loop       |               0.003 |             0.004 |            0.345 |
| chunk_size |               0.002 |             0.002 |            0.218 |
| prompt     |               0.002 |             0.003 |            0.216 |
| reranker   |               0.002 |             0.002 |            0.212 |
| retriever  |               0     |            -0     |            0.014 |
| engine     |               0     |             0     |            0.005 |
| top_k      |              -0     |            -0.001 |           -0.011 |

Factor ANOVA:
|                        |   sum_sq |   df |        F |   PR(>F) |   share_SS |
|:-----------------------|---------:|-----:|---------:|---------:|-----------:|
| C(model)               |   2.3571 |    5 | 483.004  |   0      |     0.5536 |
| Residual               |   0.7027 |  720 | nan      | nan      |     0.165  |
| C(model):C(prompt)     |   0.5454 |    5 | 111.77   |   0      |     0.1281 |
| C(loop)                |   0.2018 |    1 | 206.785  |   0      |     0.0474 |
| C(chunk_size)          |   0.1178 |    1 | 120.654  |   0      |     0.0277 |
| C(reranker)            |   0.1057 |    1 | 108.3    |   0      |     0.0248 |
| C(model):C(loop)       |   0.0533 |    5 |  10.9135 |   0      |     0.0125 |
| C(model):C(engine)     |   0.0501 |    5 |  10.265  |   0      |     0.0118 |
| C(model):C(chunk_size) |   0.0442 |    5 |   9.0507 |   0      |     0.0104 |
| C(model):C(top_k)      |   0.026  |    5 |   5.3337 |   0.0001 |     0.0061 |
| C(model):C(reranker)   |   0.0219 |    5 |   4.4826 |   0.0005 |     0.0051 |
| C(prompt)              |   0.0124 |    1 |  12.7379 |   0.0004 |     0.0029 |
| C(model):C(retriever)  |   0.0077 |    5 |   1.5688 |   0.1666 |     0.0018 |
| C(engine)              |   0.0054 |    1 |   5.4976 |   0.0193 |     0.0013 |
| C(retriever)           |   0.0038 |    1 |   3.901  |   0.0486 |     0.0009 |
| C(top_k)               |   0.0029 |    1 |   2.9618 |   0.0857 |     0.0007 |

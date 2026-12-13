# Prompt controls

## Scores and answer-format compliance (slice: reranker=none, loop=single)
| model          |   minimal |   minimal_alt |   reasoning |   reasoning_long |
|:---------------|----------:|--------------:|------------:|-----------------:|
| Gemma-2-2B     |     0.428 |         0.432 |       0.398 |            0.398 |
| Gemma-2-9B     |     0.521 |         0.5   |       0.514 |            0.513 |
| Granite-3.3-2B |     0.442 |         0.429 |       0.446 |            0.452 |
| Granite-3.3-8B |     0.498 |         0.477 |       0.538 |            0.539 |
| Llama-3.1-8B   |     0.484 |         0.471 |       0.492 |            0.521 |
| Llama-3.2-3B   |     0.431 |         0.444 |       0.441 |            0.454 |
| Phi-4-mini     |     0.428 |         0.416 |       0.457 |            0.451 |
| Qwen2.5-1.5B   |     0.362 |         0.379 |       0.212 |            0.389 |
| Qwen2.5-3B     |     0.361 |         0.392 |       0.424 |            0.424 |
| Qwen2.5-7B     |     0.442 |         0.446 |       0.452 |            0.458 |

Answer-tag rate:
| model          |   minimal |   minimal_alt |   reasoning |   reasoning_long |
|:---------------|----------:|--------------:|------------:|-----------------:|
| Gemma-2-2B     |     0     |         0     |       1     |            1     |
| Gemma-2-9B     |     0     |         0     |       1     |            1     |
| Granite-3.3-2B |     0.001 |         0     |       0.991 |            0.998 |
| Granite-3.3-8B |     0     |         0.062 |       0.998 |            1     |
| Llama-3.1-8B   |     0     |         0.001 |       0.767 |            0.863 |
| Llama-3.2-3B   |     0     |         0     |       0.906 |            0.98  |
| Phi-4-mini     |     0     |         0     |       0.901 |            0.902 |
| Qwen2.5-1.5B   |     0     |         0     |       0.36  |            0.868 |
| Qwen2.5-3B     |     0     |         0     |       0.968 |            0.999 |
| Qwen2.5-7B     |     0     |         0     |       0.998 |            1     |

Mean output words:
| model          |   minimal |   minimal_alt |   reasoning |   reasoning_long |
|:---------------|----------:|--------------:|------------:|-----------------:|
| Gemma-2-2B     |       2.2 |           2.3 |        36.4 |             36.4 |
| Gemma-2-9B     |       2.4 |           2.2 |        32.8 |             32.8 |
| Granite-3.3-2B |       5.7 |           8.2 |        41.2 |             42.2 |
| Granite-3.3-8B |       6.6 |           4.9 |        36   |             36.3 |
| Llama-3.1-8B   |       3.4 |           5.1 |        81.8 |             98.8 |
| Llama-3.2-3B   |       3.5 |           4.3 |        76.2 |             80.8 |
| Phi-4-mini     |       3.4 |           4.1 |        27.2 |             27   |
| Qwen2.5-1.5B   |       2.3 |           2.7 |       106.5 |            136.1 |
| Qwen2.5-3B     |       2.5 |           2.5 |        56.6 |             56.8 |
| Qwen2.5-7B     |       2.3 |           2.7 |        50.4 |             50.7 |

## Model-pair order changes between prompt variants (_m: both differences > 0.062)
| prompt_a    | prompt_b       |   pair_flip_rate |   pair_flip_rate_m |   kendall_tau_mean |   mean_abs_score_change |
|:------------|:---------------|-----------------:|-------------------:|-------------------:|------------------------:|
| minimal     | minimal_alt    |            0.1   |              0     |              0.771 |                   0.017 |
| minimal     | reasoning      |            0.119 |              0     |              0.73  |                   0.041 |
| minimal     | reasoning_long |            0.133 |              0.006 |              0.703 |                   0.031 |
| minimal_alt | reasoning      |            0.192 |              0     |              0.575 |                   0.046 |
| minimal_alt | reasoning_long |            0.178 |              0     |              0.606 |                   0.033 |
| reasoning   | reasoning_long |            0.069 |              0     |              0.828 |                   0.026 |

## Winner per prompt
| prompt         | model          |   tagged:acc |
|:---------------|:---------------|-------------:|
| minimal        | Gemma-2-9B     |        0.521 |
| minimal_alt    | Gemma-2-9B     |        0.5   |
| reasoning      | Granite-3.3-8B |        0.538 |
| reasoning_long | Granite-3.3-8B |        0.539 |

## Significant pair differences per prompt (1 = a>b, -1 = b>a)
|                                      |   minimal |   minimal_alt |   reasoning |   reasoning_long |
|:-------------------------------------|----------:|--------------:|------------:|-----------------:|
| ('Gemma-2-2B', 'Gemma-2-9B')         |        -1 |            -1 |          -1 |               -1 |
| ('Gemma-2-2B', 'Granite-3.3-2B')     |         0 |             0 |          -1 |               -1 |
| ('Gemma-2-2B', 'Granite-3.3-8B')     |        -1 |            -1 |          -1 |               -1 |
| ('Gemma-2-2B', 'Llama-3.1-8B')       |        -1 |             0 |          -1 |               -1 |
| ('Gemma-2-2B', 'Llama-3.2-3B')       |         0 |             0 |          -1 |               -1 |
| ('Gemma-2-2B', 'Phi-4-mini')         |         0 |             0 |          -1 |               -1 |
| ('Gemma-2-2B', 'Qwen2.5-1.5B')       |         1 |             1 |           1 |                0 |
| ('Gemma-2-2B', 'Qwen2.5-3B')         |         1 |             0 |           0 |                0 |
| ('Gemma-2-2B', 'Qwen2.5-7B')         |         0 |             0 |          -1 |               -1 |
| ('Gemma-2-9B', 'Granite-3.3-2B')     |         1 |             1 |           1 |                1 |
| ('Gemma-2-9B', 'Granite-3.3-8B')     |         0 |             0 |           0 |                0 |
| ('Gemma-2-9B', 'Llama-3.1-8B')       |         1 |             0 |           0 |                0 |
| ('Gemma-2-9B', 'Llama-3.2-3B')       |         1 |             1 |           1 |                1 |
| ('Gemma-2-9B', 'Phi-4-mini')         |         1 |             1 |           1 |                1 |
| ('Gemma-2-9B', 'Qwen2.5-1.5B')       |         1 |             1 |           1 |                1 |
| ('Gemma-2-9B', 'Qwen2.5-3B')         |         1 |             1 |           1 |                1 |
| ('Gemma-2-9B', 'Qwen2.5-7B')         |         1 |             1 |           1 |                1 |
| ('Granite-3.3-2B', 'Granite-3.3-8B') |        -1 |            -1 |          -1 |               -1 |
| ('Granite-3.3-2B', 'Llama-3.1-8B')   |        -1 |            -1 |          -1 |               -1 |
| ('Granite-3.3-2B', 'Llama-3.2-3B')   |         0 |             0 |           0 |                0 |
| ('Granite-3.3-2B', 'Phi-4-mini')     |         0 |             0 |           0 |                0 |
| ('Granite-3.3-2B', 'Qwen2.5-1.5B')   |         1 |             1 |           1 |                1 |
| ('Granite-3.3-2B', 'Qwen2.5-3B')     |         1 |             0 |           0 |                0 |
| ('Granite-3.3-2B', 'Qwen2.5-7B')     |         0 |             0 |           0 |                0 |
| ('Granite-3.3-8B', 'Llama-3.1-8B')   |         0 |             0 |           1 |                0 |
| ('Granite-3.3-8B', 'Llama-3.2-3B')   |         1 |             0 |           1 |                1 |
| ('Granite-3.3-8B', 'Phi-4-mini')     |         1 |             1 |           1 |                1 |
| ('Granite-3.3-8B', 'Qwen2.5-1.5B')   |         1 |             1 |           1 |                1 |
| ('Granite-3.3-8B', 'Qwen2.5-3B')     |         1 |             1 |           1 |                1 |
| ('Granite-3.3-8B', 'Qwen2.5-7B')     |         1 |             0 |           1 |                1 |
| ('Llama-3.1-8B', 'Llama-3.2-3B')     |         1 |             0 |           1 |                1 |
| ('Llama-3.1-8B', 'Phi-4-mini')       |         1 |             1 |           0 |                1 |
| ('Llama-3.1-8B', 'Qwen2.5-1.5B')     |         1 |             1 |           1 |                1 |
| ('Llama-3.1-8B', 'Qwen2.5-3B')       |         1 |             1 |           1 |                1 |
| ('Llama-3.1-8B', 'Qwen2.5-7B')       |         1 |             0 |           1 |                1 |
| ('Llama-3.2-3B', 'Phi-4-mini')       |         0 |             0 |           0 |                0 |
| ('Llama-3.2-3B', 'Qwen2.5-1.5B')     |         1 |             1 |           1 |                1 |
| ('Llama-3.2-3B', 'Qwen2.5-3B')       |         1 |             1 |           0 |                1 |
| ('Llama-3.2-3B', 'Qwen2.5-7B')       |         0 |             0 |           0 |                0 |
| ('Phi-4-mini', 'Qwen2.5-1.5B')       |         1 |             0 |           1 |                1 |
| ('Phi-4-mini', 'Qwen2.5-3B')         |         1 |             0 |           1 |                0 |
| ('Phi-4-mini', 'Qwen2.5-7B')         |         0 |             0 |           0 |                0 |
| ('Qwen2.5-1.5B', 'Qwen2.5-3B')       |         0 |             0 |          -1 |               -1 |
| ('Qwen2.5-1.5B', 'Qwen2.5-7B')       |        -1 |            -1 |          -1 |               -1 |
| ('Qwen2.5-3B', 'Qwen2.5-7B')         |        -1 |            -1 |           0 |               -1 |
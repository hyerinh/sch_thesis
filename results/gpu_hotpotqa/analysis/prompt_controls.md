# Prompt controls

## Scores and answer-format compliance (slice: reranker=none, loop=single)
| model          |   minimal |   minimal_alt |   reasoning |   reasoning_long |
|:---------------|----------:|--------------:|------------:|-----------------:|
| Gemma-2-2B     |     0.428 |         0.432 |       0.398 |            0.398 |
| Granite-3.3-2B |     0.442 |         0.429 |       0.446 |            0.452 |
| Llama-3.2-3B   |     0.431 |         0.444 |       0.441 |            0.454 |
| Phi-4-mini     |     0.428 |         0.416 |       0.457 |            0.451 |
| Qwen2.5-1.5B   |     0.362 |         0.379 |       0.212 |            0.389 |
| Qwen2.5-3B     |     0.361 |         0.392 |       0.424 |            0.424 |

Answer-tag rate:
| model          |   minimal |   minimal_alt |   reasoning |   reasoning_long |
|:---------------|----------:|--------------:|------------:|-----------------:|
| Gemma-2-2B     |     0     |             0 |       1     |            1     |
| Granite-3.3-2B |     0.001 |             0 |       0.991 |            0.998 |
| Llama-3.2-3B   |     0     |             0 |       0.906 |            0.98  |
| Phi-4-mini     |     0     |             0 |       0.901 |            0.902 |
| Qwen2.5-1.5B   |     0     |             0 |       0.36  |            0.868 |
| Qwen2.5-3B     |     0     |             0 |       0.968 |            0.999 |

Mean output words:
| model          |   minimal |   minimal_alt |   reasoning |   reasoning_long |
|:---------------|----------:|--------------:|------------:|-----------------:|
| Gemma-2-2B     |       2.2 |           2.3 |        36.4 |             36.4 |
| Granite-3.3-2B |       5.7 |           8.2 |        41.2 |             42.2 |
| Llama-3.2-3B   |       3.5 |           4.3 |        76.2 |             80.8 |
| Phi-4-mini     |       3.4 |           4.1 |        27.2 |             27   |
| Qwen2.5-1.5B   |       2.3 |           2.7 |       106.5 |            136.1 |
| Qwen2.5-3B     |       2.5 |           2.5 |        56.6 |             56.8 |

## Model-pair order changes between prompt variants (_m: both differences > 0.065)
| prompt_a    | prompt_b       |   pair_flip_rate |   pair_flip_rate_m |   kendall_tau_mean |   mean_abs_score_change |
|:------------|:---------------|-----------------:|-------------------:|-------------------:|------------------------:|
| minimal     | minimal_alt    |            0.167 |              0     |              0.643 |                   0.016 |
| minimal     | reasoning      |            0.225 |              0     |              0.518 |                   0.05  |
| minimal     | reasoning_long |            0.208 |              0.008 |              0.542 |                   0.03  |
| minimal_alt | reasoning      |            0.325 |              0     |              0.313 |                   0.051 |
| minimal_alt | reasoning_long |            0.267 |              0     |              0.42  |                   0.027 |
| reasoning   | reasoning_long |            0.125 |              0     |              0.71  |                   0.036 |

## Winner per prompt
| prompt         | model          |   tagged:acc |
|:---------------|:---------------|-------------:|
| minimal        | Granite-3.3-2B |        0.442 |
| minimal_alt    | Llama-3.2-3B   |        0.444 |
| reasoning      | Phi-4-mini     |        0.457 |
| reasoning_long | Llama-3.2-3B   |        0.454 |

## Significant pair differences per prompt (1 = a>b, -1 = b>a)
|                                    |   minimal |   minimal_alt |   reasoning |   reasoning_long |
|:-----------------------------------|----------:|--------------:|------------:|-----------------:|
| ('Gemma-2-2B', 'Granite-3.3-2B')   |         0 |             0 |          -1 |               -1 |
| ('Gemma-2-2B', 'Llama-3.2-3B')     |         0 |             0 |          -1 |               -1 |
| ('Gemma-2-2B', 'Phi-4-mini')       |         0 |             0 |          -1 |               -1 |
| ('Gemma-2-2B', 'Qwen2.5-1.5B')     |         1 |             1 |           1 |                0 |
| ('Gemma-2-2B', 'Qwen2.5-3B')       |         1 |             0 |           0 |                0 |
| ('Granite-3.3-2B', 'Llama-3.2-3B') |         0 |             0 |           0 |                0 |
| ('Granite-3.3-2B', 'Phi-4-mini')   |         0 |             0 |           0 |                0 |
| ('Granite-3.3-2B', 'Qwen2.5-1.5B') |         1 |             1 |           1 |                1 |
| ('Granite-3.3-2B', 'Qwen2.5-3B')   |         1 |             0 |           0 |                0 |
| ('Llama-3.2-3B', 'Phi-4-mini')     |         0 |             0 |           0 |                0 |
| ('Llama-3.2-3B', 'Qwen2.5-1.5B')   |         1 |             1 |           1 |                1 |
| ('Llama-3.2-3B', 'Qwen2.5-3B')     |         1 |             1 |           0 |                1 |
| ('Phi-4-mini', 'Qwen2.5-1.5B')     |         1 |             0 |           1 |                1 |
| ('Phi-4-mini', 'Qwen2.5-3B')       |         1 |             0 |           1 |                0 |
| ('Qwen2.5-1.5B', 'Qwen2.5-3B')     |         0 |             0 |          -1 |               -1 |
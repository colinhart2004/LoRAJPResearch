| run_id             | model                 | split       |   n_rows |   strict_acc |   cond_acc |   chrf_pp |   bleu |   correct |   distractor |   paraphrase |
|:-------------------|:----------------------|:------------|---------:|-------------:|-----------:|----------:|-------:|----------:|-------------:|-------------:|
| zeroshot           | Zero-Shot             | test_seen   |     1095 |       0.2247 |     0.8425 |     17.3  |  25.65 |       246 |           46 |          801 |
| zeroshot           | Zero-Shot             | test_unseen |     2854 |       0.2737 |     0.8905 |     17.96 |  26.52 |       781 |           96 |         1967 |
| zeroshot           | Zero-Shot             | flores      |     1012 |     nan      |   nan      |     23.14 |  33.85 |       nan |          nan |          nan |
| fewshot            | 12-Shot ICL           | test_seen   |     1095 |       0.2137 |     0.8509 |     17.95 |  25.99 |       234 |           41 |          818 |
| fewshot            | 12-Shot ICL           | test_unseen |     2854 |       0.267  |     0.8923 |     18.83 |  27.35 |       762 |           92 |         1992 |
| fewshot            | 12-Shot ICL           | flores      |     1012 |     nan      |   nan      |     23.48 |  33.61 |       nan |          nan |          nan |
| lora_r16_anchor    | LoRA r=16 (Anchor)    | test_seen   |     1095 |       0.4502 |     0.9029 |     24    |  32.99 |       493 |           53 |          542 |
| lora_r16_anchor    | LoRA r=16 (Anchor)    | test_unseen |     2854 |       0.2779 |     0.893  |     24.07 |  33.42 |       793 |           95 |         1962 |
| lora_r16_anchor    | LoRA r=16 (Anchor)    | flores      |     1012 |     nan      |   nan      |     24.92 |  35.42 |       nan |          nan |          nan |
| lora_r16_no_anchor | LoRA r=16 (No Anchor) | test_seen   |     1095 |       0.4639 |     0.9055 |     24.58 |  33.75 |       508 |           53 |          531 |
| lora_r16_no_anchor | LoRA r=16 (No Anchor) | test_unseen |     2854 |       0.2705 |     0.8915 |     24.25 |  33.63 |       772 |           94 |         1986 |
| lora_r16_no_anchor | LoRA r=16 (No Anchor) | flores      |     1012 |     nan      |   nan      |     24.73 |  35.34 |       nan |          nan |          nan |
| lora_r8_anchor     | LoRA r=8 (Anchor)     | test_seen   |     1095 |       0.4338 |     0.9013 |     23.4  |  32.64 |       475 |           52 |          561 |
| lora_r8_anchor     | LoRA r=8 (Anchor)     | test_unseen |     2854 |       0.2779 |     0.89   |     23.83 |  33.17 |       793 |           98 |         1961 |
| lora_r8_anchor     | LoRA r=8 (Anchor)     | flores      |     1012 |     nan      |   nan      |     24.58 |  34.83 |       nan |          nan |          nan |
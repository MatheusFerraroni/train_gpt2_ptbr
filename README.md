# Adapting GPT-2 to Brazilian Portuguese

A tokenizer trained on Portuguese text assigns different IDs to many tokens. Copying GPT-2's embedding matrix row by row would therefore give some tokens the wrong vectors. [run_clm.py](run_clm.py) matches tokens by their vocabulary strings before training.

## How the vocabulary changes

1. Train a byte-level BPE tokenizer on the local training file, targeting the original GPT-2 vocabulary size.
2. For each shared token, copy its original embedding into the row for its new ID.
3. Initialize each unseen token with the mean of the original embedding rows. Save the two token lists and the new weights for inspection.

This transfer runs when `ByteLevelBPE_tokenizer_pt_rep/` is first created. An existing tokenizer directory skips the initialization branch. Keep each experiment in its own working directory and pair the tokenizer with the matching checkpoint. Initialization can replace `new_wte_wgts/`.

## Training controls

The script adapts Hugging Face's Apache-licensed causal language modeling example. It uses PyTorch, Transformers, Datasets and Tokenizers. The optimizer is Adafactor. Four flags determine which parameter groups receive updates in the 12-block GPT-2 layout.

| Flag as spelled in the script | Parameters |
|---|---|
| `--train_slit_1` | Blocks 0 to 3 |
| `--train_slit_2` | Blocks 4 to 7 |
| `--train_slit_3` | Blocks 8 to 11 |
| `--train_slit_wte_wpe` | Token and position embeddings, final layer normalization |

All four default to true. Use `python run_clm.py --help` in a compatible environment to inspect the inherited training arguments. Supply Portuguese text through `--train_file`, a GPT-2 checkpoint through `--model_name_or_path` and a separate `--output_dir`. The script can evaluate perplexity during a training run.

The repository contains the experiment script only. It uses Transformers APIs from the 4.11 era and supplies no pinned environment, training corpus, model weights or benchmark scores.

# Third-party notices

Parts of this repository are adapted from the authors' implementation of LLOME,
<https://github.com/prescient-design/llome>, inspected at commit
`c15ef89dba98193110eda2b000c9cd30a73f3fd3` (2025-08-08). Nothing is copied
wholesale; the adapted pieces are rewritten for this project and each module's
docstring names the upstream function it follows and how it differs.

| Our module | Upstream source |
|---|---|
| `src/llome_es/data/genetic.py` | `synthetic_dataset_generator.train_optimizer` (and `holo.optim.DiscreteEvolution.step` of pytorch-holo 0.0.1, which has its own license) |
| `src/llome_es/data/sft_pairs.py` | `synthetic_dataset_formatter.find_dense_pairs`, `filter_infeasible_examples`; `finetune_utils.formatting_texts_func_edit_pairs` |
| `src/llome_es/sft/parsing.py` | `finetune_utils.truncate_after_right_bracket`, `parse_particle_and_score` |
| `src/llome_es/sft/tokenization.py` | the completion-only masking LLOME gets from trl's `DataCollatorForCompletionOnlyLM` |
| `src/llome_es/marge/logprobs.py` | `marge_trainer.MargeTrainer.get_batch_logps`, `concatenated_forward` |
| `src/llome_es/marge/loss.py` | `marge_trainer.MargeTrainer.marge_loss`, `get_batch_loss_metrics`; `finetune_utils.get_ehrlich_rewards` |

`marge_trainer.py` is itself derived from the `DPOTrainer` of Hugging Face's
`trl` library (Apache License 2.0).

## prescient-design/llome

```
MIT License

Copyright (c) 2025 Roche

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

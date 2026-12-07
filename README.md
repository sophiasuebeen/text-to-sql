# Text-to-SQL with QLoRA

**English** | [한국어](README.ko.md)

Fine-tune Qwen2.5-Coder-1.5B-Instruct to generate SQLite queries from an English question and a schema. The goal is to measure adapter gains on held-out databases within a Colab T4 memory budget.

![Demo: on a held-out school_bus question, the baseline fails with a SQL error while the E3 adapter matches the reference](docs/assets/demo.gif)

*Held-out `school_bus` question with the `qlora-r16-lr2e-4-full-e3-incremental`
adapter. The baseline references a column that does not exist (`sql_error`); the
adapter uses `NOT IN` and matches the reference rows.*

## Current results

Execution accuracy on the fixed dev subset: 278 questions from 14 databases that
were never seen in training. Baseline and adapter share the same 4-bit base model,
prompt and greedy decoding; only the adapter is switched on or off.

| Adapter | Epochs | Baseline | Adapter | Change | 95% interval |
|---|---:|---:|---:|---:|---|
| `qlora-r16-lr2e-4-full-e1` | 1 | 63.31% | 64.75% | +1.44 pp | −3.80 to +6.08 pp |
| `qlora-r16-lr2e-4-full-e3-incremental` | 3 | 63.31% | **68.71%** | **+5.40 pp** | +0.35 to +9.78 pp |

- Intervals come from a paired bootstrap that resamples databases, not questions.
- e3 is also ahead of e1 on the same questions: +3.96 pp, interval +1.48 to +6.04 pp.
- Scored with `column_order: any`, a rule adopted after these dev results existed;
  see [evaluation](docs/evaluation.md). Under the earlier positional rule the e3 gain
  was +5.04 pp with an interval touching zero.
- These are dev diagnostics. The test split has not been evaluated; it will be run
  once, for the final configuration.

## Run locally or on Colab

**Mac / CI: Python 3.12+, no model weights or CUDA libraries required.**

```bash
uv sync --frozen
uv run pytest -q
```

**Drive a Colab session from the Mac:**

```bash
# Inspect an existing mounted session.
uv run python scripts/colab_training.py status --session sql-resume

# Resume an unfinished run after Drive has been mounted.
uv run python scripts/colab_training.py resume --session sql-resume --skip-mount --session-hours 2
```

**Inference on the Colab GPU**, from the installed project with Drive mounted:

```bash
python -m text_to_sql.model.predict \
  --adapter /content/drive/MyDrive/text-to-sql/runs/qlora-r16-lr2e-4-full-e3-incremental/final \
  --db /path/to/database.sqlite \
  --question 'How many users are at least 30 years old?' \
  --mode both --execute
```

**Interactive demo on the Colab GPU.** Pick a held-out dev database and question,
or type your own. The demo shows baseline and adapter SQL side by side, runs both
in the read-only sandbox, and labels each result against the reference query.

```bash
pip install gradio
python -m text_to_sql.demo \
  --adapter /content/drive/MyDrive/text-to-sql/runs/qlora-r16-lr2e-4-full-e3-incremental/final \
  --spider-root /content/drive/MyDrive/text-to-sql/data/spider \
  --phase1 /content/drive/MyDrive/text-to-sql/artifacts/phase1 \
  --share
```

Open the printed `gradio.live` link from any browser. The link is temporary
and stops working when the Colab cell or session stops.

## Saving and inference

### What a training run saves

Each run writes to its own directory on Google Drive:

```text
runs/<run_name>/
  resume/checkpoint-<step>/   full training state (optimizer, scheduler, RNG, data position);
                              saved every 20 optimizer steps, newest 2 kept
  epochs/epoch-<k>/           adapter-only export at the end of each epoch; never pruned
  final/                      adapter weights + tokenizer + identity.json: the inference export
  identity.json               base-model revision, config hash, prompt/schema versions, package versions
  train_config.yaml, train_source.py, training.log, status.json
```

The saved model is only the LoRA adapter (about 17 MB for 4.4M parameters), not a
copy of the 1.5B base model. Inference downloads the pinned base revision and
attaches the adapter.

Checkpoints are written locally first. Each copy to Drive gets a SHA-256 manifest
of its files; the copy is hashed again on Drive, and only then is a `COMPLETE.json`
marker written with the run identity. A checkpoint without that marker, or with a
different identity, is never used. After a disconnect, training resumes from the
newest complete, identity-compatible checkpoint.

### How inference runs

1. **Check the export.** `final/` must have its completion marker, every file must
   match the manifest, and the prompt and schema versions must match the current
   code. Otherwise loading stops.
2. **Load the model.** The pinned base revision loads in 4-bit NF4 and the adapter
   is attached on top. The **baseline** is the same loaded model with the adapter
   disabled, so both conditions share weights, tokenizer and prompt.
3. **Build the prompt.** The database schema is serialized as `CREATE TABLE` text
   and placed in the chat template with the question.
4. **Generate.** Greedy decoding, at most 256 new tokens within a 2,048-token total.
   A prompt that does not fit (`prompt_overflow`) or output cut off at the limit
   (`generation_limit`) is recorded as a failure, not truncated.
5. **Extract and check the SQL.** The answer may be plain or in one code fence. It
   must parse as a single read-only statement.
6. **Execute safely (optional).** The SQL runs in a separate process against a
   read-only connection, with an allowlist of statements and functions and limits
   on time, memory and result size.

## Evaluation

The primary metric is question-weighted **execution accuracy**:

$$
\mathrm{EX}=\frac{1}{M}\sum_{i=1}^{M}
\mathbf{1}\left[\mathrm{Exec}(\widehat q_i,D_i)
\equiv\mathrm{Exec}(q_i,D_i)\right].
$$

A prediction is correct when it returns the same result as the reference query,
whatever its SQL text. Generation failures, invalid SQL and execution errors count
as wrong and stay in the denominator. Rows are compared as multisets unless the
reference orders them; columns may appear in any order. Databases, not questions,
are split, so dev and test schemas are never seen in training.

Full rules, reference-query validation and commands: [docs/evaluation.md](docs/evaluation.md).

## Model and training setup

| Setting | This experiment |
|---|---|
| Base model | `Qwen/Qwen2.5-Coder-1.5B-Instruct`, pinned revision |
| Quantization | 4-bit NF4 with double quantization; FP16 compute on T4 |
| LoRA | `r=16`, `alpha=32` (scale 2), dropout 0.05 |
| Targets | `q_proj`, `k_proj`, `v_proj`, `o_proj` in attention blocks; no MLP adapters |
| Trainable parameters | 4,358,144 out of 1,548,072,448 (about 0.28%) |
| Optimizer | `paged_adamw_8bit`; initial learning rate `2e-4`, cosine decay, 3% warmup |
| Batching | 2 examples per microbatch, 8 gradient accumulation steps; effective batch 16 |
| Data | Spider training databases minus held-out dev databases; 6,031 examples after filtering |

Adapter scope is attention-only rather than all-linear. Epochs 2 and 3 each continued
from the previous adapter with a fresh optimizer and learning-rate schedule.

## Notes: how training works

### Task

- Input:
    - Schema:   CREATE TABLE users (id INTEGER PRIMARY KEY, age INTEGER);
    - Question: How many users are at least 30 years old?
- Output:
    - SQL: SELECT COUNT(*) FROM users WHERE age >= 30;

### Training objective

- Let $x$ be the serialized schema and question, $y=(y_1,\ldots,y_T)$ the reference SQL followed by EOS, and $V$ the model vocabulary. Given the reference prefix $y_{\lt t}$, Qwen produces a hidden state $h_t$ and vocabulary logits $z_t=W_{\mathrm{head}}h_t$:

$$
p_{\theta_0,\phi}(y_t=k\mid x,y_{\lt t})
=\frac{\exp(z_{t,k})}{\sum_{j\in V}\exp(z_{t,j})}.
$$

- We freeze the base parameters $\theta_0$ and optimize the LoRA parameters $\phi$ using teacher-forced next-token cross-entropy:

$$
\min_{\phi}\;\mathcal{L}(\phi)
=-\frac{1}{N}\sum_i\sum_{t=1}^{T_i}
\log p_{\theta_0,\phi}(y_{i,t}\mid x_i,y_{i,\lt t}),
\qquad
N=\sum_i T_i
$$

- $N=$  the number of supervised tokens in an accumulation window, not the number of examples, so the loss is a per-token mean.

- SQL and EOS contribute to loss; EOS teaches stopping. Prompt and padding labels are `-100` (ignored by cross-entropy). Microbatches are right-padded to their longest sequence, with `attention_mask=0` on padding. Training sequences over 2,048 tokens are dropped and counted.

### LoRA update and initialization

For each targeted linear transformation, with biases omitted:

$$
u=\widehat W_0 a+\frac{\alpha}{r}B\,A\,\mathrm{Dropout}(a),
\qquad
A\in\mathbb{R}^{r\times d_{\mathrm{in}}},\quad
B\in\mathbb{R}^{d_{\mathrm{out}}\times r}.
$$

- Here $\widehat W_0$ represents the NF4-quantized base weights. LoRA factorizes the learned update $\Delta W=(\alpha/r)BA$, not the pretrained $W_0$. Its output is added to the base transformation.

- Default PEFT initialization gives random $A$ and zero $B$, so the adapter initially adds zero. Backpropagation and AdamW update these matrices while the base weights remain frozen.

### Code flow

```text
main() → load_config() → train()
  ├─ build_model_and_tokenizer(): load Qwen → prepare k-bit training → attach LoRA
  ├─ prepare_training_data(): schema + question + SQL → tokens and masked labels
  ├─ collate(): pad examples and turn lists into tensors
  ├─ latest_complete_checkpoint(): validate and select resume state
  └─ Trainer.train()
       ├─ Qwen2ForCausalLM.forward(): hidden states → lm_head → logits
       ├─ ForCausalLMLoss(): align next-token targets and compute cross-entropy
       ├─ backward(): accumulate adapter gradients
       └─ optimizer.step(): update adapters after an accumulation window
```

| Question | Start here |
|---|---|
| What text does the model see? | [`build_messages`](src/text_to_sql/model/prompts.py), [`build_supervised_example`](src/text_to_sql/data/prepare.py) |
| Where are the model and adapters constructed? | [`build_model_and_tokenizer`](src/text_to_sql/model/train.py) |
| Who performs forward/backward and updates? | [`Trainer` setup](src/text_to_sql/model/train.py), [Qwen forward](https://github.com/huggingface/transformers/blob/v5.22.1/src/transformers/models/qwen2/modeling_qwen2.py), [causal LM loss](https://github.com/huggingface/transformers/blob/v5.22.1/src/transformers/loss/loss_utils.py) |
| How is interrupted training recovered? | [`checkpoints.py`](src/text_to_sql/model/checkpoints.py), callbacks in [`train.py`](src/text_to_sql/model/train.py) |
| How is SQL correctness determined? | [`score_prediction`](src/text_to_sql/evaluation/score.py), [`rows_match`](src/text_to_sql/evaluation/compare.py) |
| How is a saved adapter loaded and run? | [`SQLPredictor`](src/text_to_sql/model/predict.py), [`execute_sql`](src/text_to_sql/sql/executor.py) |

## Further documentation

- [Evaluation rules and comparison commands](docs/evaluation.md)
- [Experiment records](docs/experiments.md), [data card](docs/data-card.md), and [model card](docs/model-card.md)
- [Architecture](docs/architecture.md) and [Colab command notebook](notebooks/colab-training-runbook.ipynb)
- [QLoRA paper and reference implementation](https://github.com/artidoro/qlora)
- [PEFT adapter checkpoint format](https://huggingface.co/docs/peft/developer_guides/checkpoint)

The base model is distributed under Apache-2.0; dataset and dependency terms apply separately. Weights and full databases are kept outside this repository.

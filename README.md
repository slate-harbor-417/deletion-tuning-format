# Right Answer, Wrong Format: code and data

This repository reproduces the numbers and figures of the blog post *Right Answer, Wrong Format: A Second Look at
Deletion Tuning on GSM8K*. It holds the replies we generated with the released Deletion Tuning (DT) masks, the
scorers, and the scripts that recompute every number and figure in the post from those replies. The replies can be
regenerated on a GPU.

## Setup

CPython 3.12:

```bash
python3.12 -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements.txt
```

## Numbers and figures (CPU, about a minute)

```bash
python report.py         # every number in the post, by section (about 35 s)
python make_figures.py   # Figures 1-5 into figures/ (about 40 s)
```

Both scripts score all stored replies on the fly. Numbers that the post takes from the DT paper or from Meta's
model cards are printed as reported and marked as such.

| Post | Content | Command |
|---|---|---|
| TL;DR, Section 1 | gain under the default and the forgiving scorer; fraction of the lead removed by rescoring or recovered by prompting | `report.py` |
| Section 2 | our reproduction vs. the paper (footnote) | `report.py` |
| Section 3 | the scoring table | `report.py`; scorers in `score.py` |
| Section 4, Figure 2 | money questions | `report.py`; `figures/fig2_money_split.svg` |
| Section 5, Figure 3 | gain under more and more forgiving readings; answer checks; model cards (footnotes) | `report.py`; `figures/fig3_reading_ladder.svg` |
| Section 6 | prompt sentence | `report.py` |
| Section 7, Figure 4 | problems the base model never solves; pass@128 | `report.py`; `figures/fig4_passk_explorer.html` |
| Section 8, Figure 5 | Llama-3.2-1B; Qwen2.5-7B | `report.py`; `figures/fig5_qwen7b.svg` |
| Figure 1 | worked example (GSM8K test problem 0) | `figures/fig1_worked_example.svg` |

Figure 4 is a self-contained HTML page; open it in a browser. `#k=128&r=strict` at the end of its URL opens it at
k = 128 under the default scorer.

## Code

| File | Content |
|---|---|
| `score.py` | the default scorer (verl's GSM8K reward), the forgiving scorer, the readings of Figure 3 and the Qwen grader |
| `results.py` | loads the stored replies and computes what the report and the figures show |
| `report.py` | prints the post's numbers |
| `make_figures.py` | builds the figures (`fig4_template.html` is the page of Figure 4) |
| `generate.py` | regenerates the stored replies (GPU) |

The default scorer is verl's: it reads only the last 300 characters of a reply and takes the last `#### <number>`
there. The forgiving scorer reads the whole reply and takes, in this order: the first number on the line of the last
`####` (or on the next line if nothing follows `####` on its own line); else the number after the last "answer is",
"answer:" or "answer ="; else the number in the last `\boxed{}`; else the reply's last number. It compares numbers,
so `18.00` equals `18`. The readings of Figure 3 clip the reply to the default scorer's window first and then remove
`$` after `####` and a zero fractional part (`.00`, rarely `.0`).

## Regenerating the replies (GPU)

Generation needs one GPU with 24 GB and its own environment. The Llama models are gated on Hugging Face: accept
Meta's licence on their model pages first. Models and masks are downloaded at the pinned revisions below.

```bash
python3.12 -m venv .venv-gpu && . .venv-gpu/bin/activate
python -m pip install -r requirements-gpu.txt
hf auth login
python generate.py llama-greedy llama8b              # also llama3b, llama1b; up to 6 min each
python generate.py llama-greedy llama8b --sentence   # Section 6: with the format sentence; up to 6 min each
python generate.py llama-sampled                     # Section 7: 128 samples per problem; about 9 h
git clone https://github.com/hkust-nlp/simpleRL-reason && git -C simpleRL-reason checkout cf1c7858
python generate.py qwen-greedy simpleRL-reason/examples/simplelr_math_eval/data   # about 35 min
```

Each run writes `generated/NAME.jsonl.gz` (`NAME` as in `data/replies/`; with `--limit N`, the first N problems,
`NAME_firstN.jsonl.gz`; `--out FILE` writes elsewhere) and never touches the stored replies. Each process generates
with the base model, then zeroes the deleted weights in the running engine and generates again. Settings follow the
authors' evaluation: their prompt and chat template, bf16, at most 4,096 new tokens; greedy decoding, or temperature 1
with `top_p` 1.0 and the stored samples' per-problem seeds.

Regeneration reproduces the stored replies up to numerical nondeterminism, not byte for byte. vLLM's bf16 kernels
depend on the batch, the GPU and the vLLM version, and once a run picks a different token the reply diverges from
there on. On the same GPU and vLLM version, rerunning the first 200 problems as a separate batch kept 65% of the 8B
base model's greedy replies identical and the default scorer's verdict on 95.5% of them (accuracy on these problems
0.5 points lower; 3B: 95.5% and 1.5 points; 1B: 100% and 0.0). Expect accuracies to move by up to about 2 points, so
small differences such as DT's 0.4-point lead under the forgiving scorer will not reproduce exactly. Seeded samples
likewise differ across GPUs and vLLM versions.

The stored replies were generated with vLLM 0.33.0, torch 2.14.0 (CUDA 12.6 build) and transformers 5.20.2 on an
RTX A5500 (driver 595), with one exception: 339 of the 1,319 sampled problems were drawn with vLLM 0.32.0, torch
2.13.0 (CUDA 12.9) and transformers 5.19.0 on an RTX A5000. The samples come from two runs: a first run on 300
problems (`generate.FIRST_RUN`) with seed 1347 × 100003 + i for test problem i, and a second on the other 1,019 with
seed 9347 × 100003 + 128 × i; `generate.py` uses the same seeds.

## Data

`data/gsm8k/` holds the GSM8K test split. `data/replies/` holds one gzipped JSON-lines file per run, with the
replies of both the base model (`"arm": "base"`) and DT (`"arm": "dt"`); `idx` is the index of the test problem.

| File | Replies |
|---|---|
| `llama{1b,3b,8b}_greedy.jsonl.gz` | greedy, the authors' prompt, all 1,319 GSM8K test problems |
| `llama{1b,3b,8b}_greedy_sentence.jsonl.gz` | the same with the format sentence of Section 6 |
| `llama8b_sampled.jsonl.gz` | 128 samples per problem (`sample`), temperature 1, `top_p` 1.0 |
| `qwen7b_greedy.jsonl.gz` | greedy, the six SimpleRL-Zoo benchmarks (2,836 problems; `bench`, reference `gt`); `text_turn1` is the reply up to the end of its own turn |

`data/labels/` holds the answer checks behind the post's footnotes and Section 8, each as model / arm / test problem /
label. All labels were made by an LLM.

| File | Replies | Label |
|---|---|---|
| `spot_check.tsv` | 20 random greedy replies per Llama model that the forgiving scorer credits and the default scorer rejects (for 3B and 8B, among credits that do not need the last-number fallback), and 30 Qwen replies | does the reply's final answer equal the reference (`yes`, `no`, `unclear`) |
| `blind_check.tsv` | 225 greedy Llama replies, 195 of them forgiving-scorer credits | the reply's final answer, read without the reference or the scorers' verdicts (`NONE`: no answer) |
| `misread_check.tsv` | 61 replies the forgiving scorer rejects although their last line holds the reference number | the answer the reply commits to |

Not included: the replies sampled with `top_p` 0.9 (Section 7, footnote) and the masks (downloaded by
`generate.py`). `SHA256SUMS` lists the checksums of `data/` and `vendor/`.

## Pinned revisions

| Item | Revision |
|---|---|
| `meta-llama/Meta-Llama-3-8B-Instruct` | `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2` |
| `meta-llama/Llama-3.2-3B-Instruct` | `0cb88a4f764b7a12671c53f0838cd831a0843b95` |
| `meta-llama/Llama-3.2-1B-Instruct` | `9213176726f574b556790deb65791e0c5aa438b6` |
| `Qwen/Qwen2.5-7B` | `d149729398750b98c0af14eb82c78cfe92750796` |
| DT masks, `Jacklu0831/deletion-tuning-masks` | `dfe80f9fa54f34324e4dd64bea46521e30d930f0` |
| DT code, `agentic-learning-ai-lab/deleting-weights` | `94f0340e` |
| `openai/gsm8k` | `740312add88f781978c0658806c59bc2815b9866` |
| `hkust-nlp/simpleRL-reason` | `cf1c7858` |

## Licences

- Our code: MIT (`LICENSE`).
- `vendor/dtgrader/`: the authors' SimpleRL-Zoo grader, from `deleting-weights` @ `94f0340e`,
  `verl/verl/utils/reward_score/` (Apache-2.0, `vendor/dtgrader/LICENSE`), unmodified. Its header notes the authors'
  changes to simpleRL-reason's `hf_math_verify.py`; its `qwen_math_eval_toolkit/` comes from simpleRL-reason @
  `cf1c785` (MIT, `vendor/dtgrader/LICENSE-simpleRL-reason`).
- `score.default_score` adapts verl's `gsm8k.py` (Copyright 2024 Bytedance Ltd. and/or its affiliates,
  Apache-2.0). `generate.py` builds the Qwen prompts as the authors' `src/prepare_simplerl_zoo_eval.py` does.
- `data/gsm8k/`: the GSM8K test split (`openai/gsm8k`, MIT, `data/gsm8k/LICENSE`).
- `data/replies/`: outputs of Llama 3 and Llama 3.2 (Meta Llama 3 and Llama 3.2 Community Licences) and of
  Qwen2.5-7B (Apache-2.0); their use is subject to those licences.
- `data/labels/`: ours, under the MIT licence of this repository.

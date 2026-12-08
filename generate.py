"""Regenerate the stored replies with vLLM: each base model first, then the same model with its released DT mask.

Needs one GPU with 24 GB and requirements-gpu.txt. The Llama models are gated on Hugging Face: accept Meta's licence
and log in first. Replies go to generated/ (or --out), never over the stored replies in data/replies/; --limit N keeps
the first N problems.

Usage:
  python generate.py llama-greedy MODEL [--sentence]   # MODEL: llama1b, llama3b or llama8b
  python generate.py llama-sampled                      # Llama-3-8B, 128 samples per problem
  python generate.py qwen-greedy SIMPLERL_DATA          # simpleRL-reason's examples/simplelr_math_eval/data
"""

import argparse
import gzip
import json
import os
import random
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import zstandard
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.numpy import load_file

from results import gsm8k

# vLLM reads these at import. The mask is applied by editing the weights of the running engine, which needs the
# in-process engine; the stored samples were drawn with vLLM's PyTorch sampler.
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"

from vllm import LLM, RequestOutput, SamplingParams  # noqa: E402
from vllm.inputs import TokensPrompt  # noqa: E402

ROOT = Path(__file__).resolve().parent
MODELS = {  # Hugging Face repository, revision, mask folder
    "llama1b": (
        "meta-llama/Llama-3.2-1B-Instruct",
        "9213176726f574b556790deb65791e0c5aa438b6",
        "grpo/llama-3.2-1b-instruct-gsm8k",
    ),
    "llama3b": (
        "meta-llama/Llama-3.2-3B-Instruct",
        "0cb88a4f764b7a12671c53f0838cd831a0843b95",
        "grpo/llama-3.2-3b-instruct-gsm8k",
    ),
    "llama8b": (
        "meta-llama/Meta-Llama-3-8B-Instruct",
        "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2",
        "grpo/llama-3-8b-instruct-gsm8k",
    ),
    "qwen7b": ("Qwen/Qwen2.5-7B", "d149729398750b98c0af14eb82c78cfe92750796", "grpo/qwen2.5-7b-simplerl-zoo"),
}
MASKS = ("Jacklu0831/deletion-tuning-masks", "dfe80f9fa54f34324e4dd64bea46521e30d930f0")
INSTRUCTION = 'Let\'s think step by step and output the final answer after "####".'
SENTENCE = 'After "####", write only the number, with no "$" sign, units or words.'
QWEN_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
QWEN_BENCHMARKS = {
    "gsm8k": "gsm8k",
    "math500": "math500",
    "minerva": "minerva_math",
    "olympiadbench": "olympiadbench",
    "aime24": "aime24",
    "amc23": "amc23",
}
DATE = "14 Apr 2026"  # the authors' evaluation fixes the date that Llama 3.2's chat template writes into the prompt
MAX_TOKENS, MAX_MODEL_LEN = 4096, 4608
SAMPLES = 128
# The stored samples come from two runs with different seed rules: a first run on 300 random test problems, and a later
# one on the other 1,019.
FIRST_RUN = set(random.Random(348).sample(range(1319), 300))


def sampling_seed(i: int) -> int:
    """Seed of test problem i in the stored samples."""
    return 1347 * 100_003 + i if i in FIRST_RUN else 9347 * 100_003 + 128 * i


def deleted_weights(model: str) -> dict:
    """Decode a released mask: gate-projection weight name -> (shape, flat indices of the deleted weights)."""
    folder = Path(snapshot_download(MASKS[0], revision=MASKS[1], allow_patterns=f"{MODELS[model][2]}/*"))
    folder = folder / MODELS[model][2]
    config = json.loads((folder / "config.json").read_text())
    if config["format"] != "packbits_zstd":
        raise ValueError(f"unknown mask format {config['format']!r}")
    tensors = load_file(folder / "model.safetensors")
    out = {}
    for key in sorted(k for k in tensors if k.endswith(".shape")):
        name = key.removesuffix(".shape")
        shape = tuple(int(x) for x in tensors[key])
        packed = zstandard.ZstdDecompressor().decompress(tensors[f"{name}.packed"].tobytes())
        keep = np.unpackbits(np.frombuffer(packed, np.uint8))[: int(np.prod(shape))].astype(bool)
        out[name] = (shape, np.flatnonzero(~keep))
    if sum(len(idx) for _, idx in out.values()) != config["zero_params"]:
        raise ValueError("decoded mask size differs from the mask's config")
    return out


def apply_mask(llm: LLM, snapshot: str, deleted: dict) -> None:
    """Zero the deleted weights in the running engine. vLLM fuses gate_proj and up_proj into one gate_up_proj
    matrix with the gate rows first; the check against the checkpoint guards that layout."""
    name0 = "model.layers.0.mlp.gate_proj.weight"
    index = Path(snapshot) / "model.safetensors.index.json"
    file = json.loads(index.read_text())["weight_map"][name0] if index.exists() else "model.safetensors"
    with safe_open(Path(snapshot) / file, "pt") as f:
        first_rows = f.get_slice(name0)[:4]

    def zero(model: torch.nn.Module) -> int:
        n = 0
        for i, layer in enumerate(model.model.layers):
            shape, idx = deleted[f"model.layers.{i}.mlp.gate_proj.weight"]
            fused = layer.mlp.gate_up_proj.weight
            if tuple(fused.shape) != (2 * shape[0], shape[1]):
                raise RuntimeError(f"layer {i}: unexpected gate_up_proj shape {tuple(fused.shape)}")
            gate = fused.data[: shape[0]]
            if i == 0 and not torch.equal(gate[:4].cpu(), first_rows):
                raise RuntimeError("the gate rows of gate_up_proj differ from the checkpoint's gate_proj")
            gate.view(-1)[torch.as_tensor(idx, device=gate.device)] = 0
            n += len(idx)
        return n

    zeroed = sum(llm.apply_model(zero))
    if zeroed != sum(len(idx) for _, idx in deleted.values()):
        raise RuntimeError(f"zeroed {zeroed} weights, expected {sum(len(idx) for _, idx in deleted.values())}")


def generate(model: str, prompts: list[list[dict]], params: SamplingParams | list, rows_of: Callable) -> list[dict]:
    """Generate for the base model, then apply the mask and generate again; rows_of(arm, outputs, tokenizer) turns
    vLLM's outputs into stored rows."""
    # Hugging Face weights only; the repositories also hold the original checkpoint (16 GB for the 8B model).
    snapshot = snapshot_download(
        MODELS[model][0], revision=MODELS[model][1], allow_patterns=["*.json", "*.safetensors", "*.txt"]
    )
    deleted = deleted_weights(model)
    # No prefix caching: no cache entry computed with the base weights may be reused after the mask is applied.
    llm = LLM(
        model=snapshot,
        dtype="bfloat16",
        max_model_len=MAX_MODEL_LEN,
        enable_prefix_caching=False,
        seed=0,
        gpu_memory_utilization=0.85,
    )
    tok = llm.get_tokenizer()
    texts = [tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True, date_string=DATE) for p in prompts]
    ids = [TokensPrompt(prompt_token_ids=tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
    rows = rows_of("base", llm.generate(ids, params), tok)
    apply_mask(llm, snapshot, deleted)
    return rows + rows_of("dt", llm.generate(ids, params), tok)


def llama_greedy(model: str, sentence: bool, limit: int | None) -> list[dict]:
    problems = gsm8k()[:limit]
    suffix = f" {INSTRUCTION} {SENTENCE}" if sentence else f" {INSTRUCTION}"
    prompts = [[{"role": "user", "content": p["question"] + suffix}] for p in problems]

    def rows_of(arm: str, outputs: list[RequestOutput], tok) -> list[dict]:
        return [
            {"arm": arm, "idx": i, "text": o.outputs[0].text, "finish": o.outputs[0].finish_reason}
            for i, o in enumerate(outputs)
        ]

    return generate(model, prompts, SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS), rows_of)


def llama_sampled(limit: int | None) -> list[dict]:
    problems = gsm8k()[:limit]
    prompts = [[{"role": "user", "content": f"{p['question']} {INSTRUCTION}"}] for p in problems]
    params = [
        SamplingParams(temperature=1.0, top_p=1.0, n=SAMPLES, max_tokens=MAX_TOKENS, seed=sampling_seed(i))
        for i in range(len(problems))
    ]

    def rows_of(arm: str, outputs: list[RequestOutput], tok) -> list[dict]:
        return [
            {"arm": arm, "idx": i, "sample": j, "text": c.text, "finish": c.finish_reason}
            for i, o in enumerate(outputs)
            for j, c in enumerate(o.outputs)
        ]

    return generate("llama8b", prompts, params, rows_of)


def qwen_greedy(simplerl_data: Path, limit: int | None) -> list[dict]:
    """The six SimpleRL-Zoo benchmarks, with questions and answers parsed as the authors do."""
    sys.path.insert(0, str(ROOT / "vendor"))
    from dtgrader.qwen_math_eval_toolkit.parser import parse_ground_truth, parse_question

    items = []
    for bench, dataset in QWEN_BENCHMARKS.items():
        with open(simplerl_data / dataset / "test.jsonl", encoding="utf-8") as f:
            for example in (json.loads(line) for line in f if line.strip()):
                question = parse_question(example, dataset)
                if question:
                    items.append(
                        {"bench": bench, "question": question, "gt": str(parse_ground_truth(example, dataset)[1])}
                    )
    items = items[:limit]
    prompts = [
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": f"{it['question']}\n{QWEN_INSTRUCTION}"},
        ]
        for it in items
    ]

    def rows_of(arm: str, outputs: list[RequestOutput], tok) -> list[dict]:
        # Qwen2.5-7B is a base model and only stops at <|endoftext|>, so a reply can run on past its own turn;
        # the authors grade the whole text, and text_turn1 keeps the reply up to the end of its turn.
        stops = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
        rows = []
        for i, (it, o) in enumerate(zip(items, outputs, strict=True)):
            c = o.outputs[0]
            cut = next((j for j, t in enumerate(c.token_ids) if t in stops), None)
            turn1 = c.text if cut is None else tok.decode(c.token_ids[:cut], skip_special_tokens=True)
            rows.append(
                {
                    "arm": arm,
                    "idx": i,
                    "bench": it["bench"],
                    "gt": it["gt"],
                    "text": c.text,
                    "text_turn1": turn1,
                    "finish": c.finish_reason,
                }
            )
        return rows

    return generate("qwen7b", prompts, SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS), rows_of)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="run", required=True)
    p = sub.add_parser("llama-greedy")
    p.add_argument("model", choices=["llama1b", "llama3b", "llama8b"])
    p.add_argument("--sentence", action="store_true", help="add the format sentence of Section 6 to the prompt")
    sub.add_parser("llama-sampled")
    p = sub.add_parser("qwen-greedy")
    p.add_argument("simplerl_data", type=Path)
    for p in sub.choices.values():
        p.add_argument("--limit", type=int, help="only the first N problems")
        p.add_argument("--out", type=Path, help="output file (default: generated/NAME.jsonl.gz)")
    a = ap.parse_args()
    if a.run == "llama-greedy":
        name, run = (
            f"{a.model}_greedy{'_sentence' if a.sentence else ''}",
            lambda: llama_greedy(a.model, a.sentence, a.limit),
        )
    elif a.run == "llama-sampled":
        name, run = "llama8b_sampled", lambda: llama_sampled(a.limit)
    else:
        name, run = "qwen7b_greedy", lambda: qwen_greedy(a.simplerl_data, a.limit)
    out = a.out or ROOT / "generated" / f"{name}{f'_first{a.limit}' if a.limit else ''}.jsonl.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = run()
    with open(out, "wb") as raw, gzip.GzipFile("", "wb", fileobj=raw, mtime=0) as f:
        f.writelines((json.dumps(r, ensure_ascii=False) + "\n").encode() for r in rows)
    print(f"wrote {len(rows)} replies to {out}")


if __name__ == "__main__":
    main()

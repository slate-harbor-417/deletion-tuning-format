"""Load the stored replies, score them, and compute the quantities that report.py prints and make_figures.py plots.

Usage: imported by report.py and make_figures.py.
"""

import csv
import gzip
import json
import math
import re
from collections.abc import Callable, Iterator
from functools import cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from score import READINGS, default_score, forgiving_score, qwen_score

DATA = Path(__file__).resolve().parent / "data"
LLAMAS = {"llama8b": "Llama-3-8B", "llama3b": "Llama-3.2-3B", "llama1b": "Llama-3.2-1B"}
ARMS = ("base", "dt")
BENCHMARKS = {
    "gsm8k": "GSM8K",
    "math500": "MATH500",
    "minerva": "Minerva",
    "olympiadbench": "OlympiadBench",
    "aime24": "AIME24",
    "amc23": "AMC23",
}
SAMPLES = 128


def read_jsonl(path: Path) -> Iterator[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


@cache
def gsm8k() -> list[dict]:
    """GSM8K test problems in order: question, reference answer as verl extracts it, and whether it is a money
    question (a `$` in the question or the reference solution)."""
    rows = pq.read_table(DATA / "gsm8k" / "test-00000-of-00001.parquet").to_pylist()
    return [
        {
            "question": r["question"],
            "gt": re.search("#### (\\-?[0-9\\.\\,]+)", r["answer"]).group(1).replace(",", ""),
            "money": "$" in r["question"] or "$" in r["answer"].split("####")[0],
        }
        for r in rows
    ]


# ---------------------------------------------------------------------------------------------------- statistics
def bootstrap_ci(stat: Callable, *arrays, strata=None, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Percentile bootstrap over problems (arrays resampled jointly, within strata if given): (estimate, lo, hi)."""
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    rng = np.random.default_rng(seed)
    if strata is None:
        idx = rng.integers(0, n, (n_boot, n))
    else:
        groups = [np.where(strata == g)[0] for g in np.unique(strata)]
        idx = np.concatenate([g[rng.integers(0, len(g), (n_boot, len(g)))] for g in groups], axis=1)
    values = np.array([stat(*(a[i] for a in arrays)) for i in idx])
    return float(stat(*arrays)), float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def lead_ci(base: np.ndarray, dt: np.ndarray) -> tuple[float, float, float]:
    """DT's lead over the base model in points, with a paired bootstrap interval."""
    return bootstrap_ci(lambda b, d: 100 * (d.mean() - b.mean()), base, dt)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Accuracy in percent with its Wilson interval."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * p, 100 * max(0.0, centre - half), 100 * min(1.0, centre + half)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from c correct out of n samples (Chen et al., 2021)."""
    return 1.0 if n - c < k else 1.0 - math.comb(n - c, k) / math.comb(n, k)


# ---------------------------------------------------------------------------------------- Llama, greedy decoding
@cache
def greedy_replies(model: str, sentence: bool = False) -> dict[str, list[str]]:
    """Greedy replies per arm in test-set order, with the authors' prompt or with the format sentence (Section 6)."""
    out = {arm: [None] * len(gsm8k()) for arm in ARMS}
    for r in read_jsonl(DATA / "replies" / f"{model}_greedy{'_sentence' if sentence else ''}.jsonl.gz"):
        out[r["arm"]][r["idx"]] = r["text"]
    return out


@cache
def greedy_scores(model: str, sentence: bool = False) -> dict[str, dict[str, np.ndarray]]:
    """reading -> arm -> 0/1 per test problem, for every reading of Figure 3."""
    gts = [p["gt"] for p in gsm8k()]
    replies = greedy_replies(model, sentence)
    return {
        reading: {arm: np.array([score(t, gt) for t, gt in zip(replies[arm], gts, strict=True)]) for arm in ARMS}
        for reading, score in READINGS.items()
    }


def accuracy(scores: np.ndarray) -> float:
    return 100 * scores.mean()


def ladder(model: str) -> list[dict]:
    """Figure 3: base and DT accuracy under each reading, with DT's lead and its interval."""
    rows = []
    for reading, s in greedy_scores(model).items():
        lead, lo, hi = lead_ci(s["base"], s["dt"])
        rows.append(
            {"reading": reading, "base": accuracy(s["base"]), "dt": accuracy(s["dt"]), "lead": lead, "lo": lo, "hi": hi}
        )
    return rows


def money_split(model: str) -> dict[str, dict]:
    """Figure 2: DT's gain under the default scorer on money questions and on the others, and each part's share of
    the overall gain."""
    s = greedy_scores(model)["default scorer"]
    money = np.array([p["money"] for p in gsm8k()])
    total = (s["dt"] - s["base"]).sum()
    out = {}
    for part, sel in (("money", money), ("other", ~money)):
        b, d = s["base"][sel], s["dt"][sel]
        gain, lo, hi = lead_ci(b, d)
        out[part] = {
            "n": int(sel.sum()),
            "base": accuracy(b),
            "dt": accuracy(d),
            "gain": gain,
            "lo": lo,
            "hi": hi,
            "share": (d - b).sum() / total,
        }
    return out


# ------------------------------------------------------------------------------------- Llama-3-8B, 128 samples
@cache
def passk_counts() -> dict[str, np.ndarray]:
    """Correct samples (of 128) per test problem, keyed "base default", "dt forgiving" and so on."""
    gts = [p["gt"] for p in gsm8k()]
    counts = {f"{arm} {sc}": np.zeros(len(gts), int) for arm in ARMS for sc in ("default", "forgiving")}
    seen = set()
    for r in read_jsonl(DATA / "replies" / "llama8b_sampled.jsonl.gz"):
        arm, i = r["arm"], r["idx"]
        seen.add((arm, i, r["sample"]))
        counts[f"{arm} default"][i] += default_score(r["text"], gts[i])
        counts[f"{arm} forgiving"][i] += forgiving_score(r["text"], gts[i])
    if seen != {(arm, i, j) for arm in ARMS for i in range(len(gts)) for j in range(SAMPLES)}:
        raise ValueError("the sampled replies are not exactly samples 0-127 of every problem and arm")
    return counts


def mean_pass_at_k(counts: np.ndarray, k: int) -> float:
    return 100 * float(np.mean([pass_at_k(SAMPLES, int(c), k) for c in counts]))


# --------------------------------------------------------------------------------------------------- Qwen2.5-7B
RUN_ON = re.compile(r"\n\s*Subproblem \d+\s*:")


def cut_run_on(reply: str) -> str:
    """Cut a reply where, after boxing an answer, it starts a new "Subproblem N:" (Minerva prompts list earlier
    subproblems; the grader then reads the run-on's last, often empty, box)."""
    start = reply.find("\\boxed{")
    m = RUN_ON.search(reply, start) if start >= 0 else None
    return reply[: m.start()] if m else reply


@cache
def qwen() -> dict:
    """Per problem (in item order): benchmark code, the authors' grade of each arm's reply before and after the
    run-on cut, whether the reply contains `\\boxed` in its own turn, and whether it hit the length limit."""
    rows = sorted(read_jsonl(DATA / "replies" / "qwen7b_greedy.jsonl.gz"), key=lambda r: (r["idx"], r["arm"]))
    by = {arm: [r for r in rows if r["arm"] == arm] for arm in ARMS}
    problems = {tuple((r["idx"], r["bench"], r["gt"]) for r in by[arm]) for arm in ARMS}
    if len(problems) != 1 or [r["idx"] for r in by["base"]] != list(range(len(by["base"]))):
        raise ValueError("the two arms' Qwen replies are not for the same problems")
    grades = {}
    for r in rows:
        for text in {r["text"], cut_run_on(r["text"])}:
            if (text, r["gt"]) not in grades:
                grades[(text, r["gt"])] = qwen_score(text, r["gt"])
    out = {"bench": np.array([list(BENCHMARKS).index(r["bench"]) for r in by["base"]])}
    for arm in ARMS:
        out[arm] = np.array([grades[(r["text"], r["gt"])] for r in by[arm]])
        out[f"{arm} cut"] = np.array([grades[(cut_run_on(r["text"]), r["gt"])] for r in by[arm]])
        out[f"{arm} boxed"] = np.array(["\\boxed" in r["text_turn1"] for r in by[arm]])
        out[f"{arm} truncated"] = np.array([r["finish"] == "length" for r in by[arm]])
    return out


def six_mean(x: np.ndarray, bench: np.ndarray) -> float:
    """Mean of the six per-benchmark accuracies (in points), the authors' summary number."""
    return 100 * sum(x[bench == k].mean() for k in range(len(BENCHMARKS))) / len(BENCHMARKS)


def qwen_accuracy() -> list[dict]:
    """Figure 5: accuracy per benchmark (Wilson interval) and of the six-benchmark mean (bootstrap within
    benchmarks), per arm."""
    q = qwen()
    rows = []
    for k, bench in enumerate(BENCHMARKS):
        for arm in ARMS:
            x = q[arm][q["bench"] == k]
            acc, lo, hi = wilson(int(x.sum()), len(x))
            rows.append({"bench": bench, "arm": arm, "n": len(x), "acc": acc, "lo": lo, "hi": hi})
    for arm in ARMS:
        acc, lo, hi = bootstrap_ci(six_mean, q[arm], q["bench"], strata=q["bench"])
        rows.append({"bench": "six-mean", "arm": arm, "n": len(q[arm]), "acc": acc, "lo": lo, "hi": hi})
    return rows


# ----------------------------------------------------------------------------------------------- answer labels
def read_labels(name: str) -> list[dict]:
    with open(DATA / "labels" / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))

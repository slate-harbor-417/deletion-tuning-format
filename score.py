"""Scorers: the default GSM8K scorer, the forgiving scorer, the readings between them, and the Qwen2.5-7B grader.

Every scorer takes a reply and its reference answer and returns 1 (correct) or 0.

Usage: imported by results.py and report.py.
"""

import re
import sys
import warnings
from pathlib import Path

NUMBER = r"(-?[0-9][0-9,]*(?:\.[0-9]+)?)"


def default_score(reply: str, gt: str) -> int:
    """verl's GSM8K reward (method="strict"), which Deletion Tuning trains and evaluates with.

    Adapted from verl's verl/utils/reward_score/gsm8k.py (Copyright 2024 Bytedance Ltd. and/or its affiliates,
    Apache-2.0; licence text in vendor/dtgrader/LICENSE). The logic is unchanged, so that its verdicts are the
    paper's: it reads only the last 300 characters of the reply and takes the last `#### <number>` match there. That
    is the reply's final `####` whenever this lies in the window and is directly followed by a number.
    """
    tail = reply[-300:]
    found = re.findall("#### (\\-?[0-9\\.\\,]+)", tail)
    if not found:
        return 0
    return int(found[-1].replace(",", "").replace("$", "") == gt)


def stated_answer(reply: str) -> float | None:
    """The answer a reply states, read from the whole reply in this order:

    1. the first number on the line of the last `####`, or on the next line if nothing follows `####` on its own line;
    2. otherwise the number after the last "answer is", "answer:" or "answer =";
    3. otherwise the number in the last `\\boxed{}`;
    4. otherwise the reply's last number.
    """
    cut = reply.rfind("####")
    if cut >= 0:
        line = reply[cut + 4 :].lstrip(" \t*_:").lstrip("\n").split("\n", 1)[0]
        m = re.search(NUMBER, line)
        if m:
            return float(m.group(1).replace(",", ""))
    for pattern in (r"(?i)answer\s*(?:is|:|=)\s*[\*_:]*\s*\$?\s*" + NUMBER, r"\\boxed\{\s*\\?\$?\s*" + NUMBER):
        found = re.findall(pattern, reply)
        if found:
            return float(found[-1].replace(",", ""))
    found = re.findall(NUMBER, reply)
    return float(found[-1].replace(",", "")) if found else None


def forgiving_score(reply: str, gt: str) -> int:
    """1 if the stated answer equals the reference as a number (so `$18` and `18.00` both count as 18)."""
    answer = stated_answer(reply)
    return int(answer is not None and abs(answer - float(gt)) < 1e-6)


def accept_dollar(reply: str) -> str:
    return reply.replace("#### $", "#### ")


def accept_cents(reply: str) -> str:
    """Also drop a zero fractional part after `####` (`.00`, and the rarer `.0`)."""
    return re.sub(r"(#### -?[0-9][0-9,]*)\.0+(?![0-9])", r"\1", accept_dollar(reply))


# Figure 3: the default scorer applied to increasingly normalised replies, then the forgiving scorer. The reply is
# clipped to the scorer's 300-character window before it is normalised, so a reading never sees more text.
READINGS = {
    "default scorer": default_score,
    "+ accept $": lambda reply, gt: default_score(accept_dollar(reply[-300:]), gt),
    "+ accept .00": lambda reply, gt: default_score(accept_cents(reply[-300:]), gt),
    "forgiving scorer": forgiving_score,
}


def qwen_score(reply: str, gt: str) -> int:
    """The authors' SimpleRL-Zoo reward (vendored unchanged), which they use for Qwen2.5-7B on all six benchmarks."""
    vendor = str(Path(__file__).resolve().parent / "vendor")
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    with warnings.catch_warnings():  # the vendored parser has invalid escape sequences in plain string literals
        warnings.simplefilter("ignore", SyntaxWarning)
        from dtgrader.simplerl_zoo_reward import compute_score

    return int(compute_score(reply, gt))

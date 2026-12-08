"""Print every number in the post, by section, recomputed from the stored replies.

Numbers the post takes from the Deletion Tuning paper or from Meta's model cards are printed as reported and marked
as such.

Usage: python report.py
"""

import re

import numpy as np

import results as R
from score import default_score, forgiving_score

# Deletion Tuning paper: Table 1 (greedy, default scorer; Qwen: mean of six benchmarks) and Table 3 (pass@128, 8B).
PAPER_ACC = {"llama8b": (60.27, 83.55), "llama3b": (53.53, 81.49), "llama1b": (1.21, 54.44)}
PAPER_PASS128 = (95.29, 99.62)
PAPER_QWEN = (40.18, 52.32)
META_CARDS = {"llama1b": 44.4, "llama3b": 77.7, "llama8b": 79.6}  # 8-shot GSM8K accuracy
SIZE = {"llama8b": "8B", "llama3b": "3B", "llama1b": "1B"}
NAME = {"base": "base model", "dt": "DT"}


def section(title: str) -> None:
    print(f"\n{title}")


def show(label: str, value: str) -> None:
    print(f"  {label:<66} {value}")


def lead(model: str, reading: str, sentence: bool = False) -> float:
    s = R.greedy_scores(model, sentence)[reading]
    return R.accuracy(s["dt"]) - R.accuracy(s["base"])


def base_acc(model: str, reading: str, sentence: bool = False) -> float:
    return R.accuracy(R.greedy_scores(model, sentence)[reading]["base"])


def main() -> None:
    gain = {m: lead(m, "default scorer") for m in R.LLAMAS}
    kept = {m: lead(m, "forgiving scorer") for m in R.LLAMAS}
    # fraction of DT's default-scorer lead that the base model recovers with the format sentence in its prompt
    recovered = {m: (base_acc(m, "default scorer", True) - base_acc(m, "default scorer")) / gain[m] for m in R.LLAMAS}
    paper_gain = {m: dt - base for m, (base, dt) in PAPER_ACC.items()}
    gts = [p["gt"] for p in R.gsm8k()]

    section("TL;DR")
    show("8B gain, default -> forgiving scorer (points)", f"{gain['llama8b']:.0f} -> {kept['llama8b']:.1f}")

    section("1 New math skills, or a new answer format?")
    show("Gain in the paper, 8B / 3B / 1B (points, reported)", " / ".join(f"+{paper_gain[m]:.0f}" for m in R.LLAMAS))
    for m in ("llama3b", "llama8b", "llama1b"):
        show(f"{SIZE[m]} gain, default -> forgiving scorer (points)", f"{gain[m]:.0f} -> {kept[m]:.1f}")
    show(
        "Fraction of the default lead recovered by prompting, 8B / 3B",
        f"{recovered['llama8b']:.0%} / {recovered['llama3b']:.0%}",
    )
    show(
        "Fraction of the default lead removed by rescoring, 8B / 3B",
        f"{1 - kept['llama8b'] / gain['llama8b']:.0%} / {1 - kept['llama3b'] / gain['llama3b']:.0%}",
    )

    section("2 What Deletion Tuning claims and gets right")
    show("Mask size for Llama 8B, vs. full fine-tuning (reported)", "8.4 MB vs. about 30 GB")
    for m in R.LLAMAS:
        ours = [R.accuracy(R.greedy_scores(m)["default scorer"][arm]) for arm in R.ARMS]
        show(
            f"{SIZE[m]} default-scorer accuracy, base / DT: ours vs. paper",
            f"{ours[0]:.1f} / {ours[1]:.1f} vs. {PAPER_ACC[m][0]:.1f} / {PAPER_ACC[m][1]:.1f}",
        )
    q = R.qwen()
    qwen_gain = R.six_mean(q["dt"], q["bench"]) - R.six_mean(q["base"], q["bench"])
    show("Qwen2.5-7B gain, ours vs. paper (points)", f"{qwen_gain:.1f} vs. {PAPER_QWEN[1] - PAPER_QWEN[0]:.1f}")

    section("3 How a GSM8K answer is scored")
    for reply in ("#### 18", "#### $18", "#### 18.00"):
        show(
            f"Reply ends with {reply!r}: default / forgiving scorer",
            f"{default_score(reply, '18')} / {forgiving_score(reply, '18')}",
        )

    section("4 Why the base model fails: the dollar sign")
    money = np.array([p["money"] for p in R.gsm8k()])
    show("Money questions", f"{money.sum()} of {len(money):,} ({money.mean():.0%})")
    split = R.money_split("llama8b")
    show("Share of the 8B default-scorer gain from money questions", f"{split['money']['share']:.1%}")
    show(
        "8B gain on money / other questions (points)", f"+{split['money']['gain']:.0f} / +{split['other']['gain']:.0f}"
    )
    for model, reading, arm in (
        ("llama8b", "default scorer", "base"),
        ("llama8b", "default scorer", "dt"),
        ("llama8b", "forgiving scorer", "base"),
        ("llama3b", "forgiving scorer", "base"),
    ):
        x = R.greedy_scores(model)[reading][arm]
        show(
            f"{SIZE[model]} {NAME[arm]}, {reading}: money / other questions",
            f"{R.accuracy(x[money]):.0f}% / {R.accuracy(x[~money]):.0f}%",
        )
    replies = R.greedy_replies("llama8b")
    for arm in R.ARMS:
        n = sum("#### $" in replies[arm][i] for i in np.flatnonzero(money))
        show(f"8B {NAME[arm]}: money answers containing '#### $'", f"{n} of {money.sum()} ({n / money.sum():.0%})")

    section("5 How much of the gain is format")
    dollar_lead = lead("llama8b", "+ accept $")
    show("8B gain if the scorer accepted '$' (points)", f"{gain['llama8b']:.0f} -> {dollar_lead:.0f}")
    show("Fraction of the 8B default lead removed by accepting '$'", f"{1 - dollar_lead / gain['llama8b']:.0%}")
    show(
        "8B base model, default -> forgiving scorer",
        f"{base_acc('llama8b', 'default scorer'):.0f}% -> {base_acc('llama8b', 'forgiving scorer'):.0f}%",
    )
    show("Gain under the forgiving scorer, 8B / 3B (points)", f"{kept['llama8b']:+.1f} / {kept['llama3b']:+.1f}")
    show(
        "Fraction of the default lead removed by rescoring, 8B / 3B",
        f"{1 - kept['llama8b'] / gain['llama8b']:.0%} / {1 - kept['llama3b'] / gain['llama3b']:.0%}",
    )
    print("  Figure 3: accuracy (%), DT's lead (points) and its 95% interval")
    for m in R.LLAMAS:
        for r in R.ladder(m):
            show(
                f"  {SIZE[m]}, {r['reading']}: base / DT; lead [interval]",
                f"{r['base']:.1f} / {r['dt']:.1f}; {r['lead']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}]",
            )
    spot = [r for r in R.read_labels("spot_check.tsv") if r["model"] in R.LLAMAS]
    show(
        "Spot check: extra forgiving credits labelled correct",
        f"{sum(r['label'] == 'yes' for r in spot)} of "
        f"{len(spot)} (" + ", ".join(f"{sum(r['model'] == m for r in spot)} {SIZE[m]}" for m in R.LLAMAS) + ")",
    )
    blind = [
        r
        for r in R.read_labels("blind_check.tsv")
        if forgiving_score(R.greedy_replies(r["model"])[r["arm"]][int(r["idx"])], gts[int(r["idx"])])
    ]
    correct = [r for r in blind if r["label"] != "NONE" and float(r["label"]) == float(gts[int(r["idx"])])]
    show("Blind check: forgiving credits labelled with the reference answer", f"{len(correct)} of {len(blind)}")
    show(
        "Base accuracy, 1B / 3B / 8B: Meta model cards (reported)",
        " / ".join(f"{META_CARDS[m]:.1f}" for m in ("llama1b", "llama3b", "llama8b")),
    )
    for reading in ("forgiving scorer", "default scorer"):
        show(
            f"Base accuracy, 1B / 3B / 8B: {reading}",
            " / ".join(f"{base_acc(m, reading):.1f}" for m in ("llama1b", "llama3b", "llama8b")),
        )

    section("6 Can a prompt sentence do the same?")
    for m in ("llama8b", "llama3b"):
        show(
            f"{SIZE[m]} base model, default scorer: without -> with the sentence",
            f"{base_acc(m, 'default scorer'):.0f}% -> {base_acc(m, 'default scorer', True):.0f}% "
            f"(recovers {recovered[m]:.0%} of DT's lead)",
        )
    for m in ("llama8b", "llama3b"):
        replies = R.greedy_replies(m, True)
        n = [sum("#### $" in t for t in replies[arm]) for arm in R.ARMS]
        show(f"{SIZE[m]} replies containing '#### $' with the sentence: base / DT", f"{n[0]} / {n[1]} of {len(gts):,}")
    for m in ("llama8b", "llama3b"):
        show(
            f"{SIZE[m]} base model, forgiving scorer: without -> with the sentence",
            f"{base_acc(m, 'forgiving scorer'):.1f}% -> {base_acc(m, 'forgiving scorer', True):.1f}%",
        )
    for reading in ("default scorer", "forgiving scorer"):
        show(
            f"DT minus base, both with the sentence, {reading}: 8B / 3B",
            f"{lead('llama8b', reading, True):+.2f} / {lead('llama3b', reading, True):+.2f}",
        )

    section('7 The "never solved" problems are mostly format too')
    c = R.passk_counts()
    never = c["base default"] == 0
    rescued = never & (c["base forgiving"] > 0)
    rest = never & ~rescued
    show("Problems the 8B base model never solves in 128 tries (default)", f"{never.sum()}")
    show("Of these, solved by DT at least once (default)", f"{(never & (c['dt default'] > 0)).sum()}")
    show("Of these, solved by the base model (forgiving)", f"{rescued.sum()} of {never.sum()}")
    show("Of the remaining, solved by DT (forgiving)", f"{(rest & (c['dt forgiving'] > 0)).sum()} of {rest.sum()}")
    show(
        "Of the rescued, never solved by DT (forgiving)",
        f"{(rescued & (c['dt forgiving'] == 0)).sum()} of {rescued.sum()}",
    )
    show("DT's pass@128 lead: paper (reported)", f"{PAPER_PASS128[1] - PAPER_PASS128[0]:.1f}")
    for sc in ("default", "forgiving"):
        lead128 = R.mean_pass_at_k(c[f"dt {sc}"], 128) - R.mean_pass_at_k(c[f"base {sc}"], 128)
        show(f"DT's pass@128 lead: ours, {sc} scorer (points)", f"{lead128:+.2f}")

    section("8 Where Deletion Tuning does more than format")
    s = R.greedy_scores("llama1b")["forgiving scorer"]
    misread = [
        r
        for r in R.read_labels("misread_check.tsv")
        if r["model"] == "llama1b" and r["label"] != "NONE" and float(r["label"]) == float(gts[int(r["idx"])])
    ]
    fixed = {arm: s[arm].copy() for arm in R.ARMS}
    for r in misread:
        fixed[r["arm"]][int(r["idx"])] = 1
    show("1B gain under the forgiving scorer (points)", f"{kept['llama1b']:.1f}")
    show(
        f"  after crediting the {len(misread)} right answers it misreads (labels)",
        f"{R.accuracy(fixed['dt']) - R.accuracy(fixed['base']):.1f}",
    )
    replies = R.greedy_replies("llama1b", True)
    s = R.greedy_scores("llama1b", True)["default scorer"]
    for arm in R.ARMS:
        n = sum(bool(re.search(r"####-?\d", t)) for t in replies[arm])
        show(
            f"1B {NAME[arm]} with the sentence: '####18' replies; default scorer",
            f"{n} of {len(replies[arm]):,}; {R.accuracy(s[arm]):.1f}%",
        )
    show("Qwen2.5-7B base replies containing \\boxed in their own turn", f"{q['base boxed'].mean():.0%}")
    show("Qwen2.5-7B gain, ours vs. paper (points)", f"{qwen_gain:.1f} vs. {PAPER_QWEN[1] - PAPER_QWEN[0]:.1f}")
    # The post's "at most 1.3 from format" is the sum of two format diagnostics. A wrong answer inside a box counts
    # as wrong, not as a format miss.
    unboxed = (q["base"] == 0) & (q["dt"] == 1) & ~q["base boxed"] & ~q["base truncated"]
    unboxed = R.six_mean(unboxed.astype(float), q["bench"])
    run_on = qwen_gain - (R.six_mean(q["dt cut"], q["bench"]) - R.six_mean(q["base cut"], q["bench"]))
    show("  DT-only wins, base reply complete and without \\boxed (points)", f"{unboxed:.2f}")
    show("  change in the gain when run-ons are cut (points)", f"{run_on:.2f}")
    show("  sum: the post's 'at most ... from format' (points)", f"{unboxed + run_on:.1f}")
    print("  Figure 5: accuracy (%) and its 95% interval")
    for r in R.qwen_accuracy():
        show(
            f"  {R.BENCHMARKS.get(r['bench'], 'six-benchmark mean')}, {NAME[r['arm']]} (n = {r['n']:,})",
            f"{r['acc']:.1f} [{r['lo']:.1f}, {r['hi']:.1f}]",
        )


if __name__ == "__main__":
    main()

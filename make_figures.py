"""Build the post's five figures from the stored replies into figures/.

Figures 1-3 and 5 are SVGs; Figure 4 is a self-contained HTML page (inline SVG and JavaScript) built from
fig4_template.html. Text is laid out with Liberation Sans (Arial metrics) and set in the Helvetica/Arial stack.

Usage: python make_figures.py
"""

import json
import re
import textwrap
from pathlib import Path

import matplotlib
import matplotlib.text

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

import results as R  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
W = 6.8  # width in inches, about the width of the blog's text column
INK, MID, RULE, ACC, GREY, AXIS, BG = "#1d1d1f", "#6e6e73", "#d2d2d7", "#0071e3", "#8e8e93", "#9a9aa0", "#ffffff"
SANS = "'Helvetica Neue', Helvetica, Arial, system-ui, sans-serif"
plt.rcParams.update(
    {
        "font.family": ["Liberation Sans", "DejaVu Sans"],
        "font.size": 11,
        "text.color": INK,
        "text.parse_math": False,
        "svg.fonttype": "none",
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK,
        "xtick.color": AXIS,
        "xtick.labelcolor": MID,
        "xtick.labelsize": 10,
        "xtick.major.size": 4,
        "ytick.color": AXIS,
        "ytick.labelcolor": INK,
        "ytick.major.size": 0,
        "lines.solid_capstyle": "butt",
    }
)
MS, LW = 7.5, 1.8


def save_svg(fig: plt.Figure, name: str) -> None:
    """Save with the browser font stack; pieces of one multi-colour line (gid "line-<id>-<n>", placed side by side)
    become one <text> of <tspan>s, so the colours stay adjacent whatever font the browser picks."""
    path = OUT / f"{name}.svg"
    fig.savefig(path, metadata={"Creator": None, "Date": None})
    plt.close(fig)
    svg = re.sub(r"font-family: [^;\"]*", "font-family: " + SANS, path.read_text(encoding="utf-8"))
    piece = re.compile(r'[ \t]*<g id="line-([a-z0-9]+)-(\d+)">\s*<text([^>]*)>([^<]*)</text>\s*</g>\n?')
    groups = {}
    for m in piece.finditer(svg):
        groups.setdefault(m.group(1), []).append(m)
    for gid, ms in sorted(groups.items(), key=lambda kv: -kv[1][0].start()):  # from the end: offsets stay valid
        spans = "".join(
            f'<tspan style="fill: {re.search(r"fill: (#[0-9a-f]{6})", m.group(3)).group(1)}">{m.group(4)}</tspan>'
            for m in ms
        )
        merged = f'   <g id="line-{gid}">\n   <text{ms[0].group(3)} xml:space="preserve">{spans}</text>\n  </g>\n'
        svg = svg[: ms[0].start()] + merged + svg[ms[-1].end() :]
    path.write_text(svg, encoding="utf-8")


def clean(ax: plt.Axes) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4)


def dot(ax: plt.Axes, x: float, y: float, ci: tuple[float, float], color: str, ms: float = MS) -> None:
    ax.plot(ci, [y, y], color=color, lw=LW, zorder=3)
    ax.plot([x], [y], "o", ms=ms, color=color, mec=BG, mew=1.0, zorder=4)


def label(ax: plt.Axes, text: str, xy: tuple[float, float], dx: float, color: str, **kw) -> None:
    """A direct label dx points to the left (dx < 0) or right of a data point."""
    ha = "right" if dx < 0 else "left"
    ax.annotate(text, xy, xytext=(dx, 0), textcoords="offset points", ha=ha, va="center", color=color, **kw)


# ------------------------------------------------------------------------------------- Figure 1: worked example
EX_BIG, EX_SMALL = 10.5, 9.0  # font sizes (pt): titles and final lines; replies and the reference answer
EX_M, EX_GUT = 0.15, 0.4  # outer margin and column gutter (in)
EX_PITCH = EX_SMALL * 1.5 / 72  # reply line pitch (in)
EX_WRAP = 0.9  # wrap at 90% of the column, so a slightly wider browser font still fits
OPERATORS = {"-", "+", "=", "x"}


class PathText(matplotlib.text.Text):
    """Text drawn as glyph outlines, so the question keeps its serif italic in any browser."""

    def draw(self, renderer) -> None:
        with plt.rc_context({"svg.fonttype": "path"}):
            super().draw(renderer)


def final_line(reply: str) -> str:
    return [line for line in reply.strip().split("\n") if line.strip()][-1].strip()


def reply_body(reply: str) -> str:
    """The reply without its final line, with runs of blank lines collapsed to one."""
    body = reply.rstrip()[: -len(final_line(reply))].rstrip()
    return re.sub(r"\n{3,}", "\n\n", "\n".join(line.rstrip() for line in body.split("\n"))).strip("\n")


def worked_example() -> plt.Figure:
    """GSM8K test problem 0 (the first one) with the 8B base model's and DT's greedy replies."""
    problem, replies = R.gsm8k()[0], R.greedy_replies("llama8b")
    H = 7.0  # canvas height (in), cropped to the content at the end; one data unit is one inch
    fig = plt.figure(figsize=(W, H), dpi=400)  # high dpi: text widths measured nearly unhinted
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    renderer, inverse = fig.canvas.get_renderer(), ax.transData.inverted()

    def box(t: matplotlib.text.Text):
        return t.get_window_extent(renderer=renderer).transformed(inverse)

    def width(text: str, **kw) -> float:  # advance width; the trailing "|" keeps trailing spaces in the measure
        t1, t2 = ax.text(0, 0, text + "|", **kw), ax.text(0, 0, "|", **kw)
        w = box(t1).width - box(t2).width
        t1.remove()
        t2.remove()
        return w

    col = (W - 2 * EX_M - EX_GUT) / 2
    question = textwrap.fill(" ".join(problem["question"].split()), 98)
    serif = {"fontsize": EX_BIG, "style": "italic", "family": "STIXGeneral", "linespacing": 1.3, "color": INK}
    t = ax.add_artist(PathText(EX_M, H - EX_M, question, va="top", clip_on=False, **serif))
    t = ax.text(EX_M, box(t).y0 - 0.1, f"Correct answer: {problem['gt']}", fontsize=EX_SMALL, color=MID, va="top")
    y_title = box(t).y0 - 0.38
    small = {"fontsize": EX_SMALL}
    bottoms = []
    for c, (arm, title) in enumerate((("base", "Base model"), ("dt", "Deletion Tuning"))):
        x0 = EX_M + c * (col + EX_GUT)
        ax.text(x0, y_title, title, fontsize=EX_BIG, weight="bold", color=ACC if arm == "dt" else INK, va="baseline")
        y = y_title - 0.3 + EX_PITCH
        for para in reply_body(replies[arm][0]).split("\n"):
            if not para:
                y -= 0.5 * EX_PITCH
                continue
            item = re.match(r"\d+\. ", para)
            indent = width(item.group(0), **small) if item else 0.0  # hanging indent under a numbered item
            words = []
            for tok in para.split(" "):  # keep "16 - 3 = 13" on one line
                if words and (tok in OPERATORS or words[-1].rsplit(" ", 1)[-1] in OPERATORS):
                    words[-1] = f"{words[-1]} {tok}"
                else:
                    words.append(tok)
            line, x = "", x0
            for word in words:
                candidate = f"{line} {word}" if line else word
                if line and (x - x0) + width(candidate, **small) > EX_WRAP * col:
                    y -= EX_PITCH
                    ax.text(x, y, line, color=MID, va="baseline", **small)
                    line, x = word, x0 + indent
                else:
                    line = candidate
            y -= EX_PITCH
            ax.text(x, y, line, color=MID, va="baseline", **small)
        bottoms.append(y)
    y_final = min(bottoms) - 0.4
    big = {"fontsize": EX_BIG, "weight": "bold"}
    for c, arm in enumerate(R.ARMS):
        x = EX_M + c * (col + EX_GUT)
        for n, part in enumerate(p for p in re.split(r"(\$)", final_line(replies[arm][0])) if p):
            ax.text(x, y_final, part, color=ACC if part == "$" else INK, va="baseline", gid=f"line-{arm}-{n}", **big)
            x += width(part, **big)
    bottom = y_final - 0.06 - EX_M
    fig.set_size_inches(W, H - bottom)
    ax.set_ylim(bottom, H)
    return fig


# --------------------------------------------------------------------------------------- Figure 2: money questions
def money_split() -> plt.Figure:
    fig = plt.figure(figsize=(W, 2.35))
    ax = fig.add_axes([0.17, 0.2, 0.79, 0.74])
    n = len(R.LLAMAS)
    splits = {m: R.money_split(m) for m in R.LLAMAS}
    for i, m in enumerate(R.LLAMAS):
        y = n - 1 - i
        ax.axhline(y, color=RULE, lw=0.6, zorder=0)
        for part, color, dy in (("money", ACC, 0.14), ("other", GREY, -0.14)):
            s = splits[m][part]
            dot(ax, s["gain"], y + dy, (s["lo"], s["hi"]), color, ms=7)
    ax.axvline(0, color=MID, lw=0.6, ls=(0, (2, 2)), zorder=0)
    ax.set_yticks(range(n), list(R.LLAMAS.values())[::-1])
    ax.set_xlim(-2, 82)
    ax.set_ylim(-0.55, n - 0.35)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xlabel("Gain under the default scorer (points)", labelpad=4)
    top = splits["llama8b"]
    label(ax, "questions with a dollar amount", (top["money"]["lo"], n - 1 + 0.14), -7, ACC, fontsize=10)
    label(ax, "other questions", (top["other"]["hi"], n - 1 - 0.14), 7, GREY, fontsize=10)
    clean(ax)
    return fig


# ------------------------------------------------------------------------------------------ Figure 3: readings
def reading_ladder() -> plt.Figure:
    """Left: base accuracy under each reading, DT's default-scorer accuracy as one mark. Right: DT's lead."""
    readings = list(R.READINGS)
    rows = {m: R.ladder(m) for m in R.LLAMAS}
    ys = {(m, r): -(b * (len(readings) + 1.1) + k) for b, m in enumerate(R.LLAMAS) for k, r in enumerate(readings)}
    fig = plt.figure(figsize=(W, 3.9))
    ax = fig.add_axes([0.315, 0.12, 0.335, 0.83])
    al = fig.add_axes([0.69, 0.12, 0.215, 0.83], sharey=ax)
    right = {"transform": al.get_yaxis_transform(), "ha": "left"}  # text right of the lead panel
    for m, name in R.LLAMAS.items():
        dt = rows[m][0]["dt"]
        for r in rows[m]:
            y = ys[(m, r["reading"])]
            ax.plot([r["base"], dt], [y, y], color=RULE, lw=0.9, zorder=1)
            ax.plot([r["base"]], [y], "o", ms=6.5, color=GREY, mew=0, zorder=4)
            al.plot([r["lo"], r["hi"]], [y, y], color=INK, lw=1.4, marker="|", ms=5, mew=1.2, zorder=3)
            al.plot([r["lead"]], [y], "o", ms=3.2, color=INK, mew=0, zorder=4)
            al.text(1.04, y, f"{r['lead']:+.1f}".replace("-", "−"), va="center", fontsize=10, **right)
        y0, y1 = ys[(m, readings[0])], ys[(m, readings[-1])]
        ax.plot([dt, dt], [y1 - 0.38, y0 + 0.38], color=ACC, lw=1.8, zorder=5, solid_capstyle="round")
        ax.text(0.012, y0, name, transform=blended_transform_factory(fig.transFigure, ax.transData), va="center")
    ax.set_yticks(list(ys.values()), [r for _ in R.LLAMAS for r in readings], fontsize=9.5, color=MID)
    ax.set_xlim(0, 100)
    ax.set_ylim(min(ys.values()) - 0.6, 1.0)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Accuracy on the GSM8K test set (%)", labelpad=4)
    top, y_top = rows["llama8b"][0], ys[("llama8b", readings[0])]
    ax.text(top["dt"] + 0.6, y_top + 0.5, "Deletion Tuning", ha="right", va="bottom", color=ACC, fontsize=10)
    label(ax, "base model", (top["base"], y_top), -7, GREY, fontsize=10)
    clean(ax)
    al.axvline(0, color=MID, lw=0.6, ls=(0, (2, 2)), zorder=0)
    al.set_xlim(-3, 58)
    al.set_xticks([0, 20, 40, 60])
    al.set_xlabel("DT lead (points)", labelpad=4)
    al.text(1.04, y_top + 0.5, "lead", va="bottom", color=MID, fontsize=9.5, **right)
    clean(al)
    al.tick_params(axis="y", labelleft=False)
    return fig


# ------------------------------------------------------------------------------------- Figure 4: pass@k explorer
KS = (1, 2, 4, 8, 16, 32, 64, 128)
KDE_BINS, KDE_SIGMA, KDE_PAD = 100, 0.035, 15  # bins per axis unit, kernel width (axis units), padding (bins)
KDE_LEVELS = (30, 150, 750, 3750, 18750, 93750)  # band floors in problems per unit area
KDE_UNIT = 1000  # path coordinates in thousandths of the axes


def kde_bands(base: list[float], dt: list[float]) -> list[str]:
    """Filled contour bands of a binned Gaussian density of the dots, as SVG path data. The grid extends KDE_PAD bins
    beyond the unit square, so the piles on its edges and corners spread outward instead of being cut off."""
    h, _, _ = np.histogram2d(base, dt, bins=KDE_BINS, range=[[0, 1], [0, 1]])
    s = KDE_SIGMA * KDE_BINS
    r = int(np.ceil(4 * s))
    kernel = np.exp(-(np.arange(-r, r + 1) ** 2) / (2 * s * s))
    kernel /= kernel.sum()
    h = np.pad(h, KDE_PAD)
    for axis in (0, 1):
        padded = np.pad(h, [(r, r) if i == axis else (0, 0) for i in range(2)])
        h = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="valid"), axis, padded)
    density = (h * KDE_BINS * KDE_BINS).T  # rows: DT (y), columns: base model (x)
    centres = (np.arange(KDE_BINS + 2 * KDE_PAD) + 0.5 - KDE_PAD) / KDE_BINS
    fig = plt.figure()
    top = max(float(density.max()), KDE_LEVELS[-1]) * 1.01
    contours = fig.add_subplot().contourf(centres, centres, density, levels=[*KDE_LEVELS, top])
    paths = []
    for path in contours.get_paths():
        parts, last = [], None
        codes = path.codes if path.codes is not None else [2] * len(path.vertices)
        for (vx, vy), code in zip(path.vertices, codes, strict=True):
            q = (int(round(vx * KDE_UNIT)), int(round(vy * KDE_UNIT)))
            if code == 1:  # MOVETO
                parts.append(f"M{q[0]} {q[1]}")
            elif code == 79:  # CLOSEPOLY
                parts.append("z")
                continue
            elif q != last:
                dx, dy = q[0] - last[0], q[1] - last[1]
                parts.append(f"l{dx}{'' if dy < 0 else ' '}{dy}")
            last = q
        paths.append("".join(parts))
    plt.close(fig)
    return paths


def passk_explorer() -> str:
    c = R.passk_counts()
    data = [
        [i, R.SAMPLES, *(int(c[key][i]) for key in ("base default", "base forgiving", "dt default", "dt forgiving"))]
        for i in range(len(R.gsm8k()))
    ]
    bands = {}
    for reading, scorer in (("strict", "default"), ("stated", "forgiving")):
        for k in KS:
            base = [R.pass_at_k(R.SAMPLES, int(n), k) for n in c[f"base {scorer}"]]
            dt = [R.pass_at_k(R.SAMPLES, int(n), k) for n in c[f"dt {scorer}"]]
            bands[f"{reading}|{k}"] = kde_bands(base, dt)
    page = (ROOT / "fig4_template.html").read_text(encoding="utf-8")
    return (
        page.replace("/*DATA*/[]", json.dumps(data, separators=(",", ":")))
        .replace("/*KS*/[]", json.dumps(list(KS)))
        .replace("/*KDE*/{}", json.dumps(bands, separators=(",", ":")))
        .replace("/*KDE_UNIT*/1", str(KDE_UNIT))
    )


# ------------------------------------------------------------------------------------------- Figure 5: Qwen2.5-7B
def qwen7b() -> plt.Figure:
    rows = {(r["bench"], r["arm"]): r for r in R.qwen_accuracy()}
    names = {**R.BENCHMARKS, "six-mean": "Six-benchmark mean"}
    n = len(names)
    ys = {b: n - 1 - i + (0 if b == "six-mean" else 0.5) for i, b in enumerate(names)}
    fig = plt.figure(figsize=(W, 3.2))
    ax = fig.add_axes([0.31, 0.16, 0.65, 0.74])
    for b, y in ys.items():
        ax.axhline(y, color=RULE, lw=0.6, zorder=0)
        for arm, color, dy in (("base", GREY, -0.13), ("dt", ACC, 0.13)):
            r = rows[(b, arm)]
            dot(ax, r["acc"], y + dy, (r["lo"], r["hi"]), color)
    ax.set_yticks(
        list(ys.values()),
        [name if b == "six-mean" else f"{name} (n={rows[(b, 'base')]['n']:,})" for b, name in names.items()],
    )
    ax.axhline(0.75, color=MID, lw=0.6, zorder=0)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, n + 0.1)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Accuracy (%)", labelpad=4)
    y = ys["six-mean"]
    label(ax, "base model", (rows[("six-mean", "base")]["lo"], y - 0.13), -6, GREY)
    label(ax, "Deletion Tuning", (rows[("six-mean", "dt")]["hi"], y + 0.13), 6, ACC)
    clean(ax)
    return fig


def main() -> None:
    OUT.mkdir(exist_ok=True)
    save_svg(worked_example(), "fig1_worked_example")
    save_svg(money_split(), "fig2_money_split")
    save_svg(reading_ladder(), "fig3_reading_ladder")
    (OUT / "fig4_passk_explorer.html").write_text(passk_explorer(), encoding="utf-8")
    save_svg(qwen7b(), "fig5_qwen7b")
    print(f"wrote {', '.join(sorted(p.name for p in OUT.iterdir()))} to {OUT}")


if __name__ == "__main__":
    main()

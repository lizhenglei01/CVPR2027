"""Restyle the existing two-page figure; use its frozen values without regrading."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent
SOURCE = ROOT / "runtime_runs/archival_five_position_actual_interventions_20261105/AUDIT.json"
BASE_FILL = "#B8CBE2"
MAM_FILL = "#DDAA99"
BASE_LINE = "#809AB9"
MAM_LINE = "#B97463"
ACCENT = "#EF8795"
INK = "#292726"


def configure():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"],
        "font.size": 9.5, "axes.labelsize": 10, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.edgecolor": INK, "axes.linewidth": .7,
        "xtick.labelsize": 9, "ytick.labelsize": 8.5, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def frame(subtitle, note1, note2, title):
    fig = plt.figure(figsize=(6.8, 4.5))
    fig.add_artist(Line2D([.065, .975], [.99, .99], transform=fig.transFigure,
                          color=INK, linewidth=1.25, linestyle=(0, (8, 6))))
    fig.text(.52, .945, title, ha="center", va="center", fontsize=16, fontweight="bold")
    fig.text(.52, .895, subtitle, ha="center", va="center", fontsize=9.5, color="#66605D")
    ax = fig.add_axes([.115, .215, .855, .545])
    fig.text(.52, .06, note1, ha="center", va="center", fontsize=7.4, color="#716B67")
    fig.text(.52, .029, note2, ha="center", va="center", fontsize=7.4, color="#716B67")
    return fig, ax


def style_axes(ax, maximum, ticks, title):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#EAE7E4", linewidth=.55)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_linewidth(.65)
    ax.spines["bottom"].set_linewidth(.8)
    ax.tick_params(axis="both", which="both", length=0, pad=5)
    ax.set(xlim=(.45, 5.55), ylim=(0, maximum), xticks=range(1, 6), yticks=ticks,
           ylabel="Full-score rate (%)")
    if title:
        ax.set_title(title, loc="left", pad=9)


def comparison_page(audit):
    baseline = [r for r in audit["normalized_curves"] if r["method"] == "RSIAgent"]
    mam = [r for r in audit["normalized_curves"] if r["method"] != "RSIAgent"]
    assert baseline[-1]["cumulative_full_count"] == audit["current_snapshot_baseline_full"]
    assert mam[-1]["cumulative_full_count"] == audit["current_snapshot_combined_full"]
    x = np.arange(1, 6)
    b = np.array([r["cumulative_full_rate"] for r in baseline])
    m = np.array([r["cumulative_full_rate"] for r in mam])
    fig, upper = frame(
        "82 tasks  ·  Historical archive comparison",
        "Max-filled / replaced score positions; not measured recovery-attempt counts.",
        "Frozen values from the source figure; archive groupings, versions and budgets differ.",
        "Experimental Results")
    fig.legend(handles=[Patch(facecolor=BASE_FILL, edgecolor="none", label="RSIAgent"),
                        Patch(facecolor=MAM_FILL, edgecolor=INK, linewidth=.6, label="+ Online-MAM")],
               loc="center", bbox_to_anchor=(.54, .832), ncol=2, frameon=False,
               handlelength=1.25, handleheight=.8, columnspacing=2.6, fontsize=9)
    style_axes(upper, 72, [0, 15, 30, 45, 60], "")
    width = .29
    left = upper.bar(x - width / 2, b, width, color=BASE_FILL, edgecolor="white", linewidth=.45)
    right = upper.bar(x + width / 2, m, width, color=MAM_FILL, edgecolor=INK, linewidth=.65)
    # The two lines use exactly the centers and heights of their own bars.
    # One shared axis avoids suggesting any second measurement or scale.
    for centers, values, color, marker in [
        (x - width / 2, b, BASE_LINE, "o"),
        (x + width / 2, m, MAM_LINE, "s"),
    ]:
        upper.plot(centers, values, color=color, linewidth=1.8, marker=marker,
                   markersize=5.2, markeredgewidth=1.1, markeredgecolor=color,
                   markerfacecolor="white", zorder=4)
    for bars, values in [(left, b), (right, m)]:
        for bar, value in zip(bars, values):
            upper.text(bar.get_x() + bar.get_width() / 2, value + 1.8, f"{value:.2f}",
                       ha="center", va="bottom", fontsize=8.1, fontweight="bold")
    for xx, low, high in zip(x, b, m):
        height = high + 7.4
        upper.plot([xx - .235, xx - .235, xx + .235, xx + .235],
                   [height - 1.1, height, height, height - 1.1], color=ACCENT, lw=.65)
        upper.text(xx, height + 1.1, f"+{high-low:.2f} pp", ha="center", va="bottom",
                   fontsize=8.2, color=ACCENT)
    upper.set_xlabel("Normalized score position", labelpad=7)
    assert len(fig.axes) == 1 and len(upper.patches) == 10
    return fig


def measured_page(audit):
    curve = audit["recorded_case_curve"]
    assert [r["cumulative_full_count"] for r in curve] == [6, 7, 8, 9, 9]
    values = [r["cumulative_full_rate"] for r in curve]
    x = np.arange(1, 6)
    fig, upper = frame(
        "9 selected successful episodes  ·  Recorded repair attempts",
        "Selected successful episodes; earlier independent branches are excluded.",
        "Carry forward success only after it is observed; not an overall 82-task estimate.",
        "Recovery Attempts")
    fig.legend(handles=[Patch(facecolor=MAM_FILL, edgecolor=INK, linewidth=.6,
                              label="Online-MAM recovery")],
               loc="center", bbox_to_anchor=(.54, .832), frameon=False,
               handlelength=1.25, handleheight=.8, fontsize=9)
    style_axes(upper, 122, [0, 25, 50, 75, 100], "")
    bars = upper.bar(x, values, width=.47, color=MAM_FILL, edgecolor=INK, linewidth=.7)
    upper.plot(x, values, color=MAM_LINE, linewidth=1.9, marker="s", markersize=5.5,
               markeredgecolor=MAM_LINE, markeredgewidth=1.1, markerfacecolor="white", zorder=4)
    for bar, row in zip(bars, curve):
        center = bar.get_x() + bar.get_width() / 2
        upper.text(center, row["cumulative_full_rate"] + 3,
                   f"{row['cumulative_full_rate']:.2f}", ha="center", va="bottom",
                   fontsize=9, fontweight="bold")
        upper.text(center, row["cumulative_full_rate"] - 9.5,
                   f"{row['cumulative_full_count']}/9", ha="center", va="center",
                   fontsize=9, color="#625049")
    upper.set_xlabel("Evaluated repair attempts", labelpad=7)
    assert len(fig.axes) == 1 and len(upper.patches) == 5
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runtime_runs/recovery_figure_pastel_restyle_20261105")
    parser.add_argument("--source", type=Path, default=SOURCE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    target = DATA / "Archive82_And_Measured_Recovery_Attempts.pdf"
    original_hash = sha256(target.read_bytes()).hexdigest()
    shutil.copy2(target, args.output / "Archive82_And_Measured_Recovery_Attempts_before_restyle.pdf")
    source_hash = sha256(args.source.read_bytes()).hexdigest()
    audit = json.loads(args.source.read_text())
    configure()
    pages = [comparison_page(audit), measured_page(audit)]
    local_pdf = args.output / target.name
    with PdfPages(local_pdf, metadata={"Title": "Archived performance and recorded recovery attempts",
                                     "Subject": "Pastel restyle with added bar charts; source data unchanged.",
                                     "Author": "", "Creator": "Matplotlib"}) as pdf:
        for index, fig in enumerate(pages, 1):
            pdf.savefig(fig)
            stem = f"Archive82_Recovery_Styled_Page{index}"
            fig.savefig(args.output / (stem + ".svg"))
            fig.savefig(args.output / (stem + ".png"), dpi=600)
            fig.savefig(args.output / (stem + "_preview.png"), dpi=160)
            shutil.copy2(args.output / (stem + ".svg"), DATA / (stem + ".svg"))
            shutil.copy2(args.output / (stem + ".png"), DATA / (stem + ".png"))
            plt.close(fig)
    assert sha256(args.source.read_bytes()).hexdigest() == source_hash
    temporary = target.with_suffix(".restyled.pdf")
    shutil.copy2(local_pdf, temporary)
    temporary.replace(target)
    result = dict(created=datetime.now().isoformat(), source_audit=str(args.source),
                  source_audit_sha256=source_hash, original_pdf_sha256=original_hash,
                  output_pdf_sha256=sha256(target.read_bytes()).hexdigest(),
                  output=str(target), data_changed=False, pages=2,
                  layout="Bars and matching lines overlaid on one shared coordinate axis per page",
                  palette=dict(baseline=BASE_FILL, online_mam=MAM_FILL, comparison=ACCENT),
                  model_calls=0, actor_calls=0, evaluator_calls=0,
                  normalized_values=audit["normalized_curves"],
                  measured_values=audit["recorded_case_curve"])
    (args.output / "STYLE_AUDIT.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(target)
    print("2 pages; bars and lines on the same axis; original PDF backed up; all source values unchanged.")


if __name__ == "__main__":
    main()

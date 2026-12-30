"""The figure in the README, from results/evaluation.json.

    python3 scripts/plot.py        (after evaluate.py)
"""

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
RANKS = (1, 2, 4, 8, 16, 32, 64)
OTHERS = {"full": ("Everything", "#d93025", "*"), "top-2": ("Last two blocks", "#f29900", "s"), "embeddings": ("Token embeddings", "#9334e6", "D"),
          "norms": ("Normalisation gains", "#5f6368", "v"), "lora-8-attention": ("LoRA rank 8, attention only", "#12b5cb", "P")}
SHARES = (("01pct", 0.001), ("1pct", 0.01), ("10pct", 0.1), ("", 1.0))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=pathlib.Path, default=ROOT / "results/evaluation.json")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs/overview.png")
    arguments = parser.parse_args()
    results = json.loads(arguments.results.read_text())
    runs, base = results["runs"], results["base"]
    figure, ((skill, kept), (data, rank)) = plt.subplots(2, 2, figsize=(13, 9.2))

    def fixed(rank):
        """The run of this rank with alpha 16. At rank 8 that is the plain run, whose alpha is twice the rank."""
        return "lora-8" if rank == 8 else f"lora-{rank}-alpha16"

    lora = [runs[fixed(r)] for r in RANKS if fixed(r) in runs]
    growing = [runs[f"lora-{r}"] for r in RANKS if f"lora-{r}" in runs]
    skill.plot([r["trained"] for r in growing], [r["loss"] for r in growing], "o--", color="#8ab4f8", lw=1.5, mfc="white", label="LoRA, alpha twice the rank")
    if "lora-64-slow" in runs:
        skill.plot(runs["lora-64-slow"]["trained"], runs["lora-64-slow"]["loss"], "o", color="#8ab4f8", ms=9, mfc="white", mew=2,
                   label="... rank 64 again at a quarter of the learning rate")
    skill.plot([r["trained"] for r in lora], [r["loss"] for r in lora], "o-", color="#1a73e8", lw=2, label="LoRA, rank 1 to 64, alpha 16")
    for r in lora:
        skill.annotate(str(r["rank"]), (r["trained"], r["loss"]), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8, color="#1a73e8")
    for name, (label, colour, marker) in OTHERS.items():
        if name in runs:
            skill.plot(runs[name]["trained"], runs[name]["loss"], marker, color=colour, ms=11 if marker == "*" else 7, label=label)
    skill.set_xscale("log")
    skill.set_xlabel(f"values trained (of {base['parameters']:,})")
    skill.set_ylabel("loss on held-out Pig Latin (lower is better)")
    skill.set_title(f"The new skill (before any training: {base['loss']:.2f})")
    skill.legend(frameon=False, fontsize=8.5)

    shown = [("full", "Everything"), ("top-2", "Last two blocks"), ("embeddings", "Token embeddings"), ("norms", "Normalisation gains")]
    shown += [(fixed(r), f"LoRA rank {r}") for r in (1, 8, 64)]
    shown = [(n, label) for n, label in shown if n in runs]
    colours = [OTHERS[n][1] if n in OTHERS else "#1a73e8" for n, _ in shown]
    kept.barh(range(len(shown)), [runs[n]["english_loss"] for n, _ in shown], color=colours)
    kept.axvline(base["english_loss"], color="#202124", lw=1, ls="--")
    kept.text(base["english_loss"], len(shown) - 0.35, " before fine-tuning", fontsize=8.5, va="center")
    for i, (n, _) in enumerate(shown):
        kept.text(runs[n]["english_loss"] + 0.03, i, f"{runs[n]['english_loss']:.2f}", va="center", fontsize=8.5)
    kept.set_yticks(range(len(shown)))
    kept.set_yticklabels([label for _, label in shown], fontsize=9)
    kept.invert_yaxis()
    kept.set_ylim(len(shown) - 0.1, -0.6)
    kept.set_xlabel("loss on plain English afterwards (lower is better)")
    kept.set_title("Plain English afterwards")

    for prefix, label, colour, marker in (("full", "Everything", "#d93025", "*"), ("lora-8", "LoRA rank 8", "#1a73e8", "o")):
        points = [(share, runs[f"{prefix}-{tag}" if tag else prefix]) for tag, share in SHARES if (f"{prefix}-{tag}" if tag else prefix) in runs]
        data.plot([100 * s for s, _ in points], [r["loss"] for _, r in points], marker + "-", color=colour, lw=2, ms=10 if marker == "*" else 6, label=label)
    data.set_xscale("log")
    data.set_xticks([0.1, 1, 10, 100])
    data.set_xticklabels(["0.1%", "1%", "10%", "100%"])
    data.set_xlabel(f"share of the fine-tuning text used (100% is {runs['full']['tokens_of_data'] / 1e6:.0f} million tokens)")
    data.set_ylabel("loss on held-out Pig Latin")
    data.set_title("With less text to learn from")
    data.legend(frameon=False, fontsize=9)

    shares = results["rank_of_full_fine_tuning"]["share_of_change_in_top_directions"]
    rank.bar(range(len(RANKS)), [100 * shares[str(r)] for r in RANKS], color="#d93025", width=0.6)
    for i, r in enumerate(RANKS):
        rank.text(i, 100 * shares[str(r)] + 1, f"{100 * shares[str(r)]:.0f}%", ha="center", fontsize=8.5)
    rank.set_xticks(range(len(RANKS)))
    rank.set_xticklabels([str(r) for r in RANKS])
    rank.set_ylim(0, 108)
    rank.set_xlabel("top directions of each weight's change")
    rank.set_ylabel("share of the change they hold (%)")
    rank.set_title("How low-rank full fine-tuning's own change is")
    for axis in (skill, kept, data, rank):
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    arguments.out.parent.mkdir(exist_ok=True)
    figure.savefig(arguments.out, dpi=120, metadata={"Software": None})


if __name__ == "__main__":
    main()

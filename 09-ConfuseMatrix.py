"""Plot all five directions for the test file recorded at training time."""

import argparse
from pathlib import Path
from heldout import confusion
from replay import DIRECTIONS


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("recording", type=Path)
    cli.add_argument("--output", type=Path, default=Path("outputs/confusion.png"))
    args = cli.parse_args()
    cm = confusion(args.model, args.recording)
    from matplotlib.figure import Figure

    fig = Figure(figsize=(6, 5), layout="constrained")
    ax = fig.subplots()
    ax.imshow(cm, cmap="Blues", vmin=0)
    for i in range(5):
        for j in range(5):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "#153659",
            )
    ax.set_xticks(range(5), DIRECTIONS)
    ax.set_yticks(range(5), DIRECTIONS)
    ax.set(
        xlabel="Predicted direction",
        ylabel="Cue",
        title=f"Held-out recording · {cm.trace()}/{cm.sum()} correct",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()

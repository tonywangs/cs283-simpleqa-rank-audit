"""Generate the paper's break-even plot as a standalone SVG."""
import argparse
import csv
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, tostring

ROOT = Path(__file__).resolve().parents[1]


def plot(scores_file, output):
    """Draw the utility gap from the two models' archived outcome counts."""
    with scores_file.open(encoding="utf-8", newline="") as source:
        scores = {row["model"]: row for row in csv.DictReader(source)}
    minimax = scores["minimax-m2.7"]
    qwen = scores["qwen3.6-flash"]
    n = sum(int(minimax[key]) for key in ("correct", "wrong", "abstain"))
    if n == 0 or n != sum(int(qwen[key]) for key in ("correct", "wrong", "abstain")):
        raise ValueError("The two models must have the same positive question count.")
    correct_gap = int(minimax["correct"]) - int(qwen["correct"])
    wrong_savings = int(qwen["wrong"]) - int(minimax["wrong"])
    if not wrong_savings or not 0 <= -correct_gap / wrong_savings <= 4:
        raise ValueError("Expected a break-even cost within the plotted range 0–4.")
    crossing = -correct_gap / wrong_savings
    svg = Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        viewBox="0 0 620 230",
        width="620",
        height="230",
        role="img",
    )
    SubElement(
        svg, "title"
    ).text = "MiniMax M2.7 minus Qwen3.6 Flash by wrong-answer cost"
    SubElement(svg, "rect", width="620", height="230", fill="white")

    def label(x, y, content, align="middle"):
        SubElement(
            svg,
            "text",
            x=str(x),
            y=str(y),
            attrib={
                "text-anchor": align,
                "font-family": "Arial, sans-serif",
                "font-size": "13",
            },
        ).text = content

    def x(cost):
        return 65 + cost * 130

    def y(utility):
        return 170 - (utility + 6) * 9

    def line(x1, y1, x2, y2, stroke, width=1):
        SubElement(
            svg,
            "line",
            x1=str(x1),
            y1=str(y1),
            x2=str(x2),
            y2=str(y2),
            stroke=stroke,
            attrib={"stroke-width": str(width)},
        )

    label(65, 19, "Utility gap per 100 questions", "start")
    for tick in (-4, 0, 4, 8):
        line(x(0), y(tick), x(4), y(tick), "#666" if tick == 0 else "#ccc")
        label(57, y(tick) + 4, str(tick), "end")
    line(
        x(0),
        y(100 * correct_gap / n),
        x(4),
        y(100 * (correct_gap + 4 * wrong_savings) / n),
        "#111",
        2,
    )
    SubElement(svg, "circle", cx=str(x(crossing)), cy=str(y(0)), r="4")
    label(x(crossing) + 7, y(0) + 18, f"Break-even {crossing:.2f}", "start")
    for tick in range(5):
        label(x(tick), 189, str(tick))
    label(325, 214, "Cost of one wrong answer in units of one correct answer")
    output.write_bytes(tostring(svg, encoding="utf-8", xml_declaration=True))


def main():
    """Read the archived scores CSV and write Figure 1."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scores", type=Path, default=ROOT / "results/archive_scores.csv"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "results/figure1.svg")
    args = parser.parse_args()
    try:
        plot(args.scores, args.out)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

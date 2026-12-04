"""Recompute score-rule sensitivity, paired intervals and topic deletions."""
import csv
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
RULES = ("accuracy", "F1", "U1", "U9")


def save(name, header, rows):
    """Write a derived CSV to the repository results directory."""
    with (ROOT / "results" / name).open("w") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def official():
    """Rescore the published aggregate rows and count pairwise direction changes."""
    with (ROOT / "data/published.csv").open() as f:
        rows = list(csv.DictReader(f))
    scores = {}
    for row in rows:
        correct, attempted, f1 = [
            Fraction(row[k]) for k in ("correct", "attempted", "f1")
        ]
        wrong = attempted - correct
        scores[row["model"]] = [correct, f1, correct - wrong, correct - 9 * wrong]
    pairs = list(combinations(scores, 2))
    output = []
    # Compare actual F1 signs so the calculation also handles a baseline tie.
    for rule in (0, 2, 3):
        diffs = [
            (scores[a][1] - scores[b][1]) * (scores[a][rule] - scores[b][rule])
            for a, b in pairs
        ]
        output.append(
            (
                RULES[rule],
                sum(d < 0 for d in diffs),
                sum(d == 0 for d in diffs),
                sum(d > 0 for d in diffs),
            )
        )
    save("official_reversals.csv", ["rule", "reverse", "tie", "agree"], output)
    save(
        "official_scores.csv",
        ["model", *RULES],
        [[m, *map(float, v)] for m, v in scores.items()],
    )
    crossings = []
    for a, b in pairs:
        ca, cb = scores[a][0], scores[b][0]
        dw = ca - scores[a][2] - (cb - scores[b][2])
        if dw and (ca - cb) / dw >= 0:
            crossings.append((a, b, float((ca - cb) / dw)))
    save("crossings.csv", ["a", "b", "wrong_cost_at_tie"], crossings)


def scores(grades):
    """Last axis contains shared items. Returns one array per rule."""
    c = (grades == "A").mean(axis=-1)
    w = (grades == "B").mean(axis=-1)
    return 100 * np.array([c, 2 * c / (1 + c + w), c - w, c - 9 * w])


def archive():
    """Estimate paired score gaps, intervals, and leave-one-topic-out ranges."""
    with (ROOT / "data/matched.csv").open() as f:
        rows = list(csv.DictReader(f))
    models = list(rows[0])[2:]
    x = np.array([[r[m] for r in rows] for m in models])
    if len({r["id"] for r in rows}) != len(rows) or not np.isin(x, list("ABC")).all():
        raise ValueError(
            "Matched grades must have unique question IDs and only A/B/C grades."
        )
    n = x.shape[1]
    point = scores(x)
    save(
        "archive_scores.csv",
        ["model", "correct", "wrong", "abstain", *RULES],
        [
            [m, *[(x[j] == l).sum() for l in "ABC"], *point[:, j]]
            for j, m in enumerate(models)
        ],
    )
    rng = np.random.default_rng(283)
    # Keep each resample paired across models and cap peak memory by batching.
    blocks = []
    for _ in range(100):
        idx = rng.integers(0, n, size=(100, n))
        blocks.append(scores(x[:, idx]))
    bootstrap = np.concatenate(blocks, axis=2)
    topic = np.array([r["topic"] for r in rows])
    deletions = np.stack([scores(x[:, topic != t]) for t in sorted(set(topic))], axis=2)
    out = []
    for j, k in combinations(range(len(models)), 2):
        diff = bootstrap[:, j] - bootstrap[:, k]
        lo, hi = np.percentile(diff, [2.5, 97.5], axis=1)
        deleted = deletions[:, j] - deletions[:, k]
        for i, rule in enumerate(RULES):
            out.append(
                [
                    models[j],
                    models[k],
                    rule,
                    point[i, j] - point[i, k],
                    lo[i],
                    hi[i],
                    deleted[i].min(),
                    deleted[i].max(),
                ]
            )
    save(
        "paired.csv",
        ["a", "b", "rule", "gap", "low", "high", "topic_min", "topic_max"],
        out,
    )


if __name__ == "__main__":
    (ROOT / "results").mkdir(exist_ok=True)
    official()
    archive()

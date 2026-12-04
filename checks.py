"""Compute diagnostic tables from the same paired IDs and recorded local calls."""
import csv
import json
from collections import Counter
from itertools import combinations
from analyze import ROOT, save
from pilot import MODELS


def main():
    """Validate the recorded study grid and regenerate diagnostic counts."""
    with (ROOT / "data/matched.csv").open() as f:
        matrix = list(csv.DictReader(f))
    models = list(matrix[0])[2:]
    overlaps = []
    for a, b in combinations(models, 2):
        table = Counter((r[a], r[b]) for r in matrix)
        overlaps.extend((a, b, x, y, table[x, y]) for x in "ABC" for y in "ABC")
    save("overlaps.csv", ["a", "b", "grade_a", "grade_b", "count"], overlaps)
    topic_rows = []
    for topic in sorted({r["topic"] for r in matrix}):
        kept = [r for r in matrix if r["topic"] != topic]

        def correct_gap(a, b):
            return sum((r[a] == "A") - (r[b] == "A") for r in kept)

        topic_rows.append(
            [
                topic,
                len(kept),
                100 * correct_gap("deepseek-v4-pro", "qwen3.6-plus") / len(kept),
            ]
        )
    save(
        "topic_deletions.csv",
        ["topic_removed", "remaining", "deepseek_minus_qwen_plus_accuracy"],
        topic_rows,
    )
    records = list(
        map(json.loads, (ROOT / "data/pilot_outputs.jsonl").read_text().splitlines())
    )
    items = {
        r["original_index"]
        for r in json.loads((ROOT / "data/pilot_items.json").read_text())
    }
    cases = {(r["model"], r["id"], r["condition"]) for r in records}
    assert len(cases) == len(records) == 48 and cases == {
        (m, i, c) for m in MODELS for i in items for c in ("bare", "guess")
    }
    counts = Counter((r["model"], r["condition"], r["finish"]) for r in records)
    assert all(r["finish"] in {"stop", "length"} for r in records)
    save(
        "completion.csv",
        ["model", "condition", "normal_stop", "token_limit"],
        [
            [m, c, counts[m, c, "stop"], counts[m, c, "length"]]
            for m in MODELS
            for c in ("bare", "guess")
        ],
    )
    with (ROOT / "data/second_read.csv").open() as f:
        second = {int(r["case"]): r["grade"] for r in csv.DictReader(f)}
    first = json.loads((ROOT / "data/review_key.json").read_text())
    assert set(second) == {r["case"] for r in first} == set(range(1, 25))
    grades = Counter((r["historical"], second[r["case"]]) for r in first)
    save(
        "review.csv",
        ["archived", "second_read", "count"],
        [[a, b, grades[a, b]] for a in "ABC" for b in "ABC"],
    )


if __name__ == "__main__":
    main()

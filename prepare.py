"""Build matched labels from the pinned four archived runs and Google's CSV."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = {
    "deepseek-v4-pro": "153940",
    "minimax-m2.7": "165640",
    "qwen3.6-flash": "165518",
    "qwen3.6-plus": "165437",
}
CSV_HASH = "b5db21155444763543fe31b67e7cf28ce2bb225742a5b889421c5f182e2f92f5"


def main():
    """Validate the source data and rebuild the frozen matched grades and sample."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("official_csv", type=Path)
    args = parser.parse_args()
    if not args.archive.is_dir():
        parser.error(f"Archive directory does not exist: {args.archive}")
    if not args.official_csv.is_file():
        parser.error(f"Official CSV does not exist: {args.official_csv}")
    if hashlib.sha256(args.official_csv.read_bytes()).hexdigest() != CSV_HASH:
        parser.error(
            "Official dataset digest mismatch. Use the pinned Google CSV from the README."
        )
    with args.official_csv.open() as f:
        official_rows = list(csv.DictReader(f))
    official = {(r["problem"], r["answer"]): r for r in official_rows}
    if len(official) != len(official_rows) or len(official) != 1000:
        parser.error("Expected 1,000 distinct official question/reference pairs.")
    maps, meta = {}, {}
    for model, stamp in RUNS.items():
        path = args.archive / f"result/{model}/simpleqa_verified/20260429_{stamp}.json"
        if not path.is_file():
            parser.error(f"Missing pinned run file: {path}")
        run_bytes = path.read_bytes()
        expected = json.loads((ROOT / "data/provenance.json").read_text())[model][
            "sha256"
        ]
        if hashlib.sha256(run_bytes).hexdigest() != expected:
            parser.error(f"Archive digest mismatch: {path}")
        run = json.loads(run_bytes)
        mapping = {}
        for r in run["results"]:
            key = (r["query"], r["gold_answer"])
            if key in mapping or r["judge"]["grade_letter"] not in {"A", "B", "C"}:
                parser.error(
                    f"Duplicate question/reference pair or invalid grade in {path}: {key[0]}"
                )
            mapping[key] = r["judge"]["grade_letter"]
        maps[model] = mapping
        meta[model] = dict(
            rows=len(mapping),
            official_matches=len(mapping.keys() & official.keys()),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            generator=run["model_config"],
            judge=run["evaluator_config"],
        )
    if any(run["judge"] != meta[next(iter(RUNS))]["judge"] for run in meta.values()):
        parser.error("Pinned runs do not share a grader configuration.")
    with (ROOT / "data/matched.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "topic", *RUNS])
        for key, r in sorted(
            official.items(), key=lambda pair: int(pair[1]["original_index"])
        ):
            if all(key in mapping for mapping in maps.values()):
                writer.writerow(
                    [r["original_index"], r["topic"], *(maps[m][key] for m in RUNS)]
                )
    (ROOT / "data/provenance.json").write_text(json.dumps(meta, indent=2) + "\n")
    config = json.loads((ROOT / "configs/pilot.json").read_text())
    sampled = random.Random(config["seed"]).sample(official_rows, config["sample_size"])
    fields = ("original_index", "problem", "answer")
    items = [{field: row[field] for field in fields} for row in sampled]
    (ROOT / "data/pilot_items.json").write_text(json.dumps(items, indent=2))


if __name__ == "__main__":
    main()

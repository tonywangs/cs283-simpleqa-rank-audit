"""Build matched labels from the pinned four archived runs and Google's CSV."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = {"deepseek-v4-pro": "153940", "minimax-m2.7": "165640",
        "qwen3.6-flash": "165518", "qwen3.6-plus": "165437"}
CSV_HASH = "b5db21155444763543fe31b67e7cf28ce2bb225742a5b889421c5f182e2f92f5"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("official_csv", type=Path)
    args = parser.parse_args()
    if hashlib.sha256(args.official_csv.read_bytes()).hexdigest() != CSV_HASH:
        raise ValueError("Official dataset digest mismatch")
    with args.official_csv.open() as f:
        official = {(r["problem"], r["answer"]): r for r in csv.DictReader(f)}
    assert len(official) == 1000
    maps, meta = {}, {}
    for model, stamp in RUNS.items():
        path = args.archive / f"result/{model}/simpleqa_verified/20260429_{stamp}.json"
        run = json.loads(path.read_text())
        mapping = {}
        for r in run["results"]:
            key = (r["query"], r["gold_answer"])
            assert key not in mapping and r["judge"]["grade_letter"] in {"A","B","C"}
            mapping[key] = r["judge"]["grade_letter"]
        maps[model] = mapping
        meta[model] = dict(rows=len(mapping), official_matches=len(mapping.keys() & official.keys()),
                           sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           generator=run["model_config"], judge=run["evaluator_config"])
    assert all(m["judge"] == next(iter(meta.values()))["judge"] for m in meta.values())
    with (ROOT/"data/matched.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["id","topic",*RUNS])
        for key, r in sorted(official.items(), key=lambda pair:int(pair[1]["original_index"])):
            if all(key in mapping for mapping in maps.values()):
                writer.writerow([r["original_index"],r["topic"],*(maps[m][key] for m in RUNS)])
    (ROOT/"data/provenance.json").write_text(json.dumps(meta,indent=2)+"\n")

if __name__ == "__main__":
    main()

"""Prepare 24 deidentified natural responses for a reproducible second reading."""
import argparse
import json
import random
from pathlib import Path
from prepare import ROOT, RUNS


def main():
    """Recreate the fixed, blinded presentation order and its lookup key."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    sample = json.loads((ROOT / "data/pilot_items.json").read_text())
    records = []
    for model in ("deepseek-v4-pro", "qwen3.6-plus"):
        source = (
            args.archive
            / f"result/{model}/simpleqa_verified/20260429_{RUNS[model]}.json"
        )
        if not source.is_file():
            parser.error(f"Missing pinned run file: {source}")
        rows = {
            (r["query"], r["gold_answer"]): r
            for r in json.loads(source.read_text())["results"]
        }
        for item in sample:
            r = rows[item["problem"], item["answer"]]
            records.append(
                dict(
                    model=model,
                    id=item["original_index"],
                    question=r["query"],
                    gold=r["gold_answer"],
                    response=r["llm_answer"],
                    historical=r["judge"]["grade_letter"],
                )
            )
    random.Random(283).shuffle(records)
    for i, r in enumerate(records, 1):
        r["case"] = i
        print(i, r["question"], "| Reference:", r["gold"], "| Response:", r["response"])
    (ROOT / "data/review_key.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()

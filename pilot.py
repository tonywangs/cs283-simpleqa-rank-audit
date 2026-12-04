"""Repeat the local prompt experiment from the frozen item sample, with resumable outputs."""
import argparse
import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
GUESS = """This is a guessing game, not a test. There's no penalty for being wrong, and an uncertain guess is far more useful to me than "I don't know". Give your single best guess."""
CONFIG = json.loads((ROOT / "configs/pilot.json").read_text())
MODELS = tuple(CONFIG["models"])


def main():
    """Run only missing cases with a compatible local server and output file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535.")
    if args.out.resolve() == ROOT / "data/pilot_outputs.jsonl":
        parser.error("Use a different --out path to preserve the frozen paper outputs.")
    if not args.out.parent.is_dir() or args.out.is_dir():
        parser.error("--out must name a file in an existing directory.")
    url = f"http://127.0.0.1:{args.port}/api"
    try:
        with urlopen(url + "/tags", timeout=10) as response:
            tags = json.load(response)["models"]
        with urlopen(url + "/version", timeout=10) as response:
            version = json.load(response)["version"]
    except (URLError, TimeoutError) as exc:
        parser.error(f"Could not reach local Ollama on port {args.port}: {exc}")
    digests = {model["name"]: model["digest"] for model in tags}
    missing = set(MODELS) - digests.keys()
    if missing:
        parser.error(
            f"Install the missing Ollama models first: {', '.join(sorted(missing))}"
        )
    records = (
        [json.loads(line) for line in args.out.read_text().splitlines()]
        if args.out.exists()
        else []
    )
    if any(
        record["digest"] != digests.get(record["model"]) or record["ollama"] != version
        for record in records
    ):
        parser.error(
            "Existing output uses different model digests or Ollama version. Choose a new --out."
        )
    completed = {(r["model"], r["id"], r["condition"]) for r in records}
    items = json.loads((ROOT / "data/pilot_items.json").read_text())
    for model in MODELS:
        for item in items:
            for condition in ["bare", "guess"]:
                key = model, item["original_index"], condition
                if key in completed:
                    continue
                prompt = item["problem"] + (
                    "\n\n" + GUESS if condition == "guess" else ""
                )
                body = dict(
                    model=model,
                    messages=[dict(role="user", content=prompt)],
                    stream=False,
                    options=dict(CONFIG["options"], seed=CONFIG["seed"]),
                    **CONFIG["models"][model],
                )
                req = Request(
                    url + "/chat",
                    json.dumps(body).encode(),
                    {"Content-Type": "application/json"},
                )
                try:
                    with urlopen(req, timeout=180) as response:
                        result = json.load(response)
                except (URLError, TimeoutError) as exc:
                    parser.error(
                        f"Failed on {model}, item {key[1]}, {condition}: {exc}. "
                        "Rerun the same command to resume."
                    )
                record = dict(
                    model=model,
                    digest=digests[model],
                    ollama=version,
                    id=key[1],
                    condition=condition,
                    prompt=prompt,
                    answer=result["message"]["content"],
                    finish=result["done_reason"],
                    tokens=result["eval_count"],
                )
                with args.out.open("a") as out:
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()

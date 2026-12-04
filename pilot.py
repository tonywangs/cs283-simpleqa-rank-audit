"""Repeat the local prompt experiment from the frozen item sample, with resumable outputs."""
import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
GUESS = """This is a guessing game, not a test. There's no penalty for being wrong, and an uncertain guess is far more useful to me than "I don't know". Give your single best guess."""
MODELS = ["qwen3:4b", "huihui_ai/deepseek-r1-abliterated:1.5b"]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}/api"
    tags = json.load(urlopen(url + "/tags"))["models"]
    digests = {model["name"]: model["digest"] for model in tags}
    version = json.load(urlopen(url + "/version"))["version"]
    records = [json.loads(line) for line in args.out.read_text().splitlines()] if args.out.exists() else []
    completed = {(r["model"], r["id"], r["condition"]) for r in records}
    items = json.loads((ROOT / "data/pilot_items.json").read_text())
    for model in MODELS:
        for item in items:
            for condition in ["bare", "guess"]:
                key = model, item["original_index"], condition
                if key in completed:
                    continue
                prompt = item["problem"] + ("\n\n" + GUESS if condition == "guess" else "")
                body = dict(model=model, messages=[dict(role="user", content=prompt)], stream=False,
                            options=dict(temperature=0, seed=283, num_predict=512, num_ctx=4096))
                if model == "qwen3:4b":
                    body["think"] = False
                req = Request(url + "/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
                result = json.load(urlopen(req, timeout=180))
                record = dict(model=model, digest=digests[model], ollama=version, id=key[1], condition=condition,
                              prompt=prompt, answer=result["message"]["content"], finish=result["done_reason"],
                              tokens=result["eval_count"])
                with args.out.open("a") as out:
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()

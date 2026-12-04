# SimpleQA Verified rank audit

This CS 283 project measures the sensitivity of published model comparisons to the scoring rule. It combines a reanalysis of 13 published aggregate rows, 992 question-matched records for four archived generators, an independently recorded two-model prompt pilot, and a secondary AI reading of 24 archived responses.

## Repository structure

| Path | Contents |
|---|---|
| `prepare.py`, `make_review.py` | Match official questions to archived runs, regenerate the pilot sample, and rebuild the blinded review set |
| `pilot.py`, `configs/pilot.json` | Run the optional local generation experiment and inspect its settings |
| `analyze.py`, `checks.py` | Reproduce the score comparisons and diagnostic tables |
| `scripts/plot_break_even.py` | Regenerate Figure 1 from the archived scores |
| `data/`, `results/` | Frozen inputs and generated results |
| `requirements.txt` | Pinned analysis dependency |

## Reproduce the results

Use Python 3.11 or 3.12, a CPU and about 150 MB of working memory. The frozen inputs are included. No network or model access is necessary after installing NumPy. From the repository root:

    python3 -m venv .venv
    . .venv/bin/activate
    pip install -r requirements.txt
    python analyze.py
    python checks.py
    python scripts/plot_break_even.py

The scripts overwrite derived CSVs in results/ and finish in seconds on an Apple M2 Pro. All core inputs and results together use less than 1 MB. Study-level facts never depend on rerunning a stochastic hosted generator. Inspect `results/official_reversals.csv` for 4, 16, and 30 strict reversals under accuracy, U1, and U9. Open `results/figure1.svg` in a browser for the MiniMax–Qwen Flash break-even plot (1.57). The SVG uses the same data and axes as the paper figure.

## Inputs and provenance

- data/published.csv transcribes all 13 rows of [Haas et al., Table 7, v2](https://arxiv.org/html/2509.07968v2). F1 is the published figure. The order is already descending F1. Correct and attempted are percentages, and wrong is attempted minus correct. Published figures are used at displayed precision.
- data/matched.csv is the exact question/reference intersection of four April 29 run files in [runshengdu/simpleqa_verified, revision bf710e1](https://github.com/runshengdu/simpleqa_verified/tree/bf710e1aa06910e92810b341a12552c6deb11eae) and the [official Google dataset](https://huggingface.co/datasets/google/simpleqa-verified/tree/0dc97e0d28d8233463e005cdc4475cc2a13ba2dc). A/B/C designate correct/incorrect/not attempted. Google lists the dataset under MIT. The archive root has no license file at this revision. Full third-party run files are retrieved from the source when needed. data/provenance.json records source hashes, run sizes and configuration fields.
- data/pilot_items.json is a uniform sample of 12 rows from Google's frozen CSV in its original row order: Python random.Random(283).sample(list(csv.DictReader(file)), 12). The fields retained are original_index, problem and answer. data/pilot_outputs.jsonl records 48 new Ollama calls, their exact prompt, returned content, model digest, token count and finish condition. No tools or conversation history. Prompt suffix from [Epoch AI](https://epoch.ai/benchmarks/simple-qa-verified). The two local installations are a convenience sample. One is the community huihui_ai DeepSeek-R1 abliterated 1.5B derivative, distinct from DeepSeek V4 Pro in the historical archive.
- data/second_read.csv contains a Codex assistant's frozen A/B/C reference-based reading, recorded from a shuffled view without model identities or historical labels. data/review_key.json maps those 24 cases to inputs, archived answers and historical labels. The reading was performed within the project chat; model version beyond the Codex session identity and decoding settings are unavailable. Replaying the downstream agreement calculation does not imply reproducibility of the assistant's judgment in a new session. These data contain no human annotations.

## Optional reconstruction from upstream

    git clone https://github.com/runshengdu/simpleqa_verified.git upstream
    git -C upstream checkout bf710e1aa06910e92810b341a12552c6deb11eae
    curl -fL https://huggingface.co/datasets/google/simpleqa-verified/resolve/0dc97e0d28d8233463e005cdc4475cc2a13ba2dc/simpleqa_verified.csv -o official.csv
    python prepare.py upstream official.csv
    python make_review.py upstream
    python analyze.py
    python checks.py
    python scripts/plot_break_even.py

`prepare.py` checks the official CSV digest and all four archived file digests against the pinned values, rejects duplicate pairs and unknown grades, and rebuilds the 12-question sample using `configs/pilot.json`. The matched file uses shared official IDs in numeric order. `make_review.py` shuffles records with seed 283, displays the unlabelled review set, and reconstructs its key. After reconstruction, `git diff --exit-code -- data results` checks for drift against the frozen files.

To repeat local generation on hardware with Ollama, install the model tags in pilot.py and compare their digests with the frozen outputs before starting. Expect several minutes on Apple Silicon and several GB of model storage. Start Ollama locally, then run:

    python pilot.py --port 11434 --out pilot_replication.jsonl

Use a new output filename for a new run. An interrupted run resumes by model, item and condition when the model digests and Ollama version match. The paper’s frozen output file is protected against reruns. Temperature zero, seed 283, 4,096 context, 512 generated tokens; Qwen think=false and the DeepSeek derivative uses its default. Different builds, quantizations and hardware can change answers. An answer that hits the ceiling remains incomplete. This repository never sends calls to hosted models.

## Map from the paper to the files

| Paper result | Input and executable | Output |
|---|---|---|
| Figure 1 | archive_scores.csv → scripts/plot_break_even.py | figure1.svg, using 100 × (−47 + 30k) / 992 |
| Tables 1, 4 and 5; break-even costs | published.csv → analyze.py | official_scores.csv, official_reversals.csv, crossings.csv |
| Tables 2 and 3 | prepare.py and provenance.json; score definitions in analyze.py | source coverage, formulas |
| Tables 6–8, Appendix B | matched.csv → analyze.py | archive_scores.csv, paired.csv |
| Table 9, discordant questions, missing-item bound | analyze.py and checks.py | paired.csv, topic_deletions.csv, overlaps.csv; omission bound = 8 × maximum per-item difference |
| Table 10, Appendix C, second reading | pilot.py, make_review.py and checks.py | completion.csv, review.csv, raw frozen records |
| Table 11 and Appendix A | Proposed reporting card and decision memo, based on this audit | Qualitative synthesis |
| Section 5.1 public reporting comparison | [Gemini 3 launch](https://blog.google/products/gemini/gemini-3/), [OpenAI on original SimpleQA](https://openai.com/index/why-language-models-hallucinate/), [Haas et al., Table 7](https://arxiv.org/html/2509.07968v2), and [Epoch AI methodology and changelog](https://epoch.ai/benchmarks/simple-qa-verified) | Document comparison and illustrative arithmetic from reported rates |

Question resampling uses NumPy seed 283, 10,000 replicates, the same sampled question indices for all models, and percentile pointwise intervals. There is no familywise correction. Utility is per hundred questions and may be negative. Topic-deletion ranges are diagnostics, not intervals. A released grade is an automated judgment. Historical prompt and parser revisions, rerun variance, deployment loss, model contamination and human accuracy remain unverified.

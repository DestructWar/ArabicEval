<p align="center"><img src="assets/banner.svg" alt="ArabicEval" width="100%"></p>

[![CI](https://github.com/DominionWar/ArabicEval/actions/workflows/ci.yml/badge.svg)](https://github.com/DominionWar/ArabicEval/actions/workflows/ci.yml)
[![Code: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-0f7a55)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-8a7434)](LICENSE-DATA)

**ArabicEval** measures how well a language model handles Arabic: Modern Standard, Saudi and Hijazi. It ships with an
original dataset, scores answers with rules you can read, and reports uncertainty next to every number.

[النسخة العربية](README.ar.md) · [Dataset card](docs/DATASET.md)

## Overview

Arabic answers are easy to mis-score. `الإجابة`, `الاجابه` and `الإجابةُ` are the same word, `٤٠٠` is `400`, and a correct
answer in Hijazi looks wrong to a matcher built for the standard language. ArabicEval normalises these differences, and
keeps them when they are the point, as in grammar questions about diacritics.

It has no runtime dependencies and needs no network unless you evaluate a model behind a server.

## Features

- **11 categories**: standard Arabic, Saudi, Hijazi, grammar, reading, reasoning, instruction following, translation,
  context, hallucination and structured output.
- **Deterministic scoring** with nine scorers, from multiple choice and chrF to JSON fields and verifiable constraints.
- **Statistics**: Wilson and bootstrap intervals, paired permutation tests, Holm adjustment.
- **Consistency**: ask each question several times and measure how often the answers agree.
- **Separate splits**: `dev` is the default, and leaderboards accept only complete `test` runs of the same dataset.
- **Human rating**: a local page that hides model names, with agreement between raters.
- **Judge panel** (optional): at least two different models, never the one being evaluated. Ratings are stored beside the
  scores and do not change them; disagreements are flagged for a person.

## Architecture

```mermaid
flowchart LR
  D[Datasets<br>JSONL, JSON, CSV] --> V[Validation<br>schema, split leakage]
  V --> P[Pipeline]
  M[Providers<br>baseline, replay,<br>Ollama, OpenAI-compatible] --> P
  P --> S[Scorers]
  S --> R[(Run file)]
  R --> C[Compare]
  R --> H[HTML report]
  R --> L[Leaderboard]
  R --> A[Human rating]
```

| Module | Role |
| --- | --- |
| `schema`, `datasets` | Item format, loading, leakage checks, content hash |
| `normalize`, `scoring/` | Arabic text handling and the scorers |
| `providers/` | Model access |
| `pipeline`, `stats`, `compare` | Running, aggregation, significance |
| `report`, `human`, `judges`, `cli` | Interfaces |

## Installation

Python 3.12 or later.

```
git clone https://github.com/DominionWar/ArabicEval
cd ArabicEval
python -m pip install .
```

## Quick start

No model is needed to try it. Baselines show what a score means before you test anything real:

```
arabiceval run --model baseline:first-choice --out runs/first.json
arabiceval report runs/first.json --out runs/first.html
```

## CLI commands

| Command | Purpose |
| --- | --- |
| `arabiceval run` | Evaluate a model and save the run |
| `arabiceval compare` | Compare two runs item by item |
| `arabiceval report` | Write an HTML report |
| `arabiceval validate` | Check a dataset |
| `arabiceval leaderboard` | Rank test-split runs as Markdown or HTML |
| `arabiceval annotate` | Rate responses by hand, without seeing model names |

Exit codes: `0` success, `1` some items could not be answered or a regression was found, `2` invalid input.

## Usage examples

Evaluate a local model with [Ollama](https://ollama.com), three answers per question:

```
arabiceval run --model ollama:MODEL --split test --repeats 3 --temperature 0.7 --out runs/model.json
```

Any OpenAI-compatible server works too. The key is read from the environment:

```
arabiceval run --model openai:MODEL --base-url https://api.example.com/v1 --out runs/model.json
```

Score answers you already have, using your own questions:

```
$ arabiceval run --dataset examples/custom.csv --model replay:examples/responses.jsonl --out runs/ex.json
replay:responses on the dev split
Category                Items   Score    95% interval  Passed
Modern Standard Arabic      1  100.0%  20.7% - 100.0%  100.0%
Logical reasoning           1  100.0%  20.7% - 100.0%  100.0%
All items                   2  100.0%  34.2% - 100.0%  100.0%
Macro score 100.0%
```

Fail a build when a new version is significantly worse:

```
arabiceval compare runs/old.json runs/new.json --fail-on-regression
```

Rate answers by hand, then check how far raters agree:

```
arabiceval annotate runs/a.json runs/b.json --rater reviewer1 --out ratings.jsonl
arabiceval annotate --summary --out ratings.jsonl
```

## Configuration

| Setting | Where |
| --- | --- |
| API key | `ARABICEVAL_API_KEY` environment variable |
| Server address | `--base-url` |
| Sampling | `--temperature`, `--seed`, `--repeats` |
| Speed | `--workers`, `--timeout` |
| Dataset | `--dataset FILE`, repeatable. See the [dataset card](docs/DATASET.md) for the format |

## Screenshots

The report for the `refuse` baseline, which answers "I don't know" to everything:

![HTML report with a score and interval for each category](assets/report.png)

## Benchmarks

Baselines on the 77 test items. **No language model has been evaluated for this release**; these are the floors a model
has to beat.

| Baseline | Macro score | Pass rate | 95% interval |
| --- | ---: | ---: | ---: |
| `random` | 15.2% | 11.7% | 6.3 – 20.7% |
| `first-choice` | 13.9% | 10.4% | 5.4 – 19.2% |
| `refuse` | 11.5% | 9.1% | 4.5 – 17.6% |
| `echo` (repeats the passage) | 9.0% | 5.2% | 2.0 – 12.6% |

Scoring runs at about 7,800 responses per second on one thread of a desktop computer (`python benchmarks/scoring.py`), so
the model is always the slow part.

## Testing

```
python -m pip install -e ".[dev]"
ruff check src tests benchmarks
mypy
pytest
```

The suite checks the statistics against published values, runs the HTTP providers against a local server, and requires
every reference answer in the dataset to pass its own scorer.

## Security considerations

- Model output is untrusted. Reports escape it and carry a content security policy that blocks network access.
- API keys come only from the environment. They are never written to runs, and redirects are refused so that a key cannot
  be forwarded to another host. Plain HTTP is allowed only for the local computer.
- The rating page listens on `127.0.0.1`, checks the `Host` header and requires a per-session token.
- Prompts and answers are sent to whichever server you choose. Do not use private data with a server you do not trust.

## Limitations

- Seven test items per category give wide intervals. Use the overall score for ranking and categories as a hint.
- The dialect items have not been reviewed by a panel of native speakers.
- Abstention is detected from phrases, so an unusual refusal can be missed. Translation uses chrF, which rewards
  similarity to a reference and not meaning. Use `annotate` where this matters.
- The test split is public and could end up in training data.

## Roadmap

- Native-speaker review of the dialect items.
- More items per category, beginning with Hijazi.
- Published results for openly licensed models.

## Contributing

New items are especially welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). Report vulnerabilities as described in
[SECURITY.md](SECURITY.md).

## License

Code: [Apache-2.0](LICENSE). Dataset: [CC BY 4.0](LICENSE-DATA).

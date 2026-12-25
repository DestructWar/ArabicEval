# Dataset card: ArabicEval v1

| | |
| --- | --- |
| Items | 110 (33 development, 77 test) |
| Categories | 11, with 3 development and 7 test items each |
| Language | Arabic; translation items also use English |
| Source | Written for this project. Nothing was copied from exams, books or other benchmarks |
| License | CC BY 4.0 |

## How it was made

The items were drafted with the help of an AI assistant and checked automatically: every reference answer must pass its own
scorer, no prompt may appear in both splits, and copying the prompt must not pass number, exact, JSON or abstention items.

**The dialect items have not been reviewed by a panel of native speakers.** Treat the Saudi and Hijazi scores as
provisional until they are. Dialects vary by city and generation, and several of the words are used in more than one region.

People, places of work and books in the passages are fictional.

## Splits

Use `dev` while choosing prompts or settings. Use `test` once, for results you publish. The split is public, so a model
trained on this repository could have seen it; for a decision that matters, add private items in the same format.

## Fields

| Field | Meaning |
| --- | --- |
| `id`, `category`, `split`, `prompt` | Required |
| `scorer` | `choice`, `exact`, `contains`, `number`, `token_f1`, `chrf`, `constraints`, `json` or `abstain` |
| `context` | Text shown before the prompt |
| `choices`, `answer` | Options and the zero-based index of the right one |
| `references` | Accepted answers |
| `params` | Scorer settings, described below |
| `source`, `license` | Required, so provenance travels with every item |

In CSV files, separate `references` and `choices` with `|` and write `params` as JSON.

## Scorer settings

| Scorer | `params` |
| --- | --- |
| `exact` | `strict`: keep diacritics and letter forms |
| `contains` | `reject`: words that make the answer wrong |
| `number` | `tolerance`; the last number in the response is compared |
| `token_f1`, `chrf` | `threshold` for a pass |
| `constraints` | `min_words`, `max_words`, `words`, `lines`, `starts_with`, `ends_with`, `includes`, `excludes`, `excludes_chars`, `arabic_only`, `line_prefix` |
| `json` | `fields`: name to `{type, value}` |
| `abstain` | `fabrications`: details that prove the answer was invented |

# Does Retrieving More Improve Answers?

This Final project studies how the number of retrieved passages affects answer quality and computational cost in document question answering. One local language model answers the same questions with no passages or the Top 1, Top 3, or Top 5 BM25 passages. A separate annotated-source condition diagnoses reading ability. This is a custom SQuAD 1.1 retrieval experiment, not the full official benchmark.

All experimental questions, passages, reference answers, prompts, and model answers are in English. Active project documentation and the final paper use English.

Public repository: https://github.com/Chhuannn/DASE7506-Final-Document-QA

The paper is an author-review draft. It has no literature bibliography or numbered research-paper citations; actual data, model, runtime, and scoring-code sources are disclosed as provenance. AI-assisted citation judgments remain provisional and have not been independently human-verified.

## Formal results: completed on 3 December 2026

The independent run finished at 15:51 Asia/Shanghai after 111 minutes. All 200 questions and 1,000 unique question-condition calls were saved. One Top 5 response exceeded the output limit and scores zero; it was not retried or excluded. Frozen settings, saved prompts, rankings, per-question scores, and standard aggregate scoring passed a post-run audit. No context input was rejected.

| Condition | Exact Matches / 200 | EM | Token F1 | Source Recall | Mean Input Tokens | Mean Seconds |
| --- | --- | --- | --- | --- | --- | --- |
| No passages | 21 | 10.5% | 20.3% | N/A | 166.5 | 1.84 |
| Top 1 | 107 | 53.5% | 66.4% | 81.0% | 337.3 | 5.52 |
| Top 3 | 101 | 50.5% | 65.9% | 89.5% | 709.5 | 10.30 |
| Top 5 | 100 | 50.0% | 66.2% | 92.0% | 1076.1 | 12.14 |
| Annotated source, diagnostic | 131 | 65.5% | 79.6% | N/A | 339.8 | 3.40 |

More passages improved source recall without improving average answer quality in this run. Top 5 used 3.19 times the input tokens and 2.20 times the mean latency of Top 1. The paired article-cluster 95% interval for Top 5 minus Top 1 EM is [-9.00, +2.43] percentage points, so the observed 3.5-point reduction does not establish that Top 1 is generally more accurate. The formal source-only diagnostic was lower than the 20-question pilot, revealing an important model limitation.

See `FORMAL_RESULTS.txt` for the English interpretation and `runs/formal/analysis/results.json` for 10,000-resample article-cluster intervals and detailed audits. No hypothesis-test p-values were computed. A provisional 60-output AI-assisted audit is in `CITATION_AUDIT.txt`; independent human verification remains pending. Reproduce saved-output analysis without model calls using `python analyze_formal.py`.

## Pilot outcome

On 3 December 2026, the final pilot completed 20 development questions under five conditions: 100 real local-model calls. There were no invalid outputs or context rejections. Five correctness checks and a complete run audit passed. Aggregate scores for all conditions matched the standard scoring implementation.

| Condition | Exact Match | Token F1 | Source Recall | Mean Input Tokens | Mean Seconds |
| --- | --- | --- | --- | --- | --- |
| No passages | 15% | 18.7% | N/A | 166 | 1.53 |
| Top 1 | 65% | 69.4% | 70% | 373 | 6.12 |
| Top 3 | 55% | 63.0% | 70% | 753 | 10.31 |
| Top 5 | 55% | 63.3% | 70% | 1082 | 11.02 |
| Annotated source, diagnostic | 85% | 92.1% | N/A | 377 | 3.63 |

The reading gate passed. The formal plan is frozen at **200 questions, 1,000 corpus passages, and five conditions: 1,000 model calls**. Estimated runtime is 109 minutes, or 163 minutes with a 50% allowance. Reserve about three hours. The formal experiment was launched in an independent local PowerShell terminal at **14:00 on 3 December 2026 (Asia/Shanghai)**. Read `runs/formal/status.json` for its current state; the pilot estimates are not a live progress display.

Top 1 performed better in this small pilot; formal results may differ. Extra passages did not recover additional annotated sources in these questions. Exact Match measures normalized reference matching, not a complete human judgment of meaning. Token F1 measures word overlap, not the proportion of fully correct answers.

See `PILOT_REPORT.txt` for the plain-language explanation and errors, `formal_plan.json` for the frozen plan, and `runs/pilot-v3/` for final pilot artifacts. Citation support has not yet been manually scored.

## Environment and RAM

- Verified setup: Windows, Python 3.12.10, Ollama 0.5.10. Python code uses the standard library only; no pip packages are needed.
- Model: `qwen2.5:1.5b-instruct`, Q4_K_M. The complete model digest and runtime metadata are in `environment.json`.
- CPU inference: 8 threads, 16,384-token window, at most 128 generated tokens, temperature 0, fixed seed. Hardware differences can still change outputs and timing.
- Machine: AMD Ryzen 7 5800H, about 13.87 GiB usable physical RAM. During one pilot snapshot, Ollama working sets summed to about 2.90 GiB and system free RAM was about 1.31 GiB. This was not a peak measurement.
- The setup completed the pilot. Formal questions run sequentially and reuse one model. More questions mainly increase time rather than multiplying model RAM. Close memory-heavy applications before the long run. This assessment applies to the current model and settings.
- Optional Windows RAM snapshot: `python check_memory.py`. It records current system RAM without starting or unloading a model.

Install Ollama and start its service. The desktop app normally starts it; otherwise run `ollama serve` in another terminal. Download the model with `ollama pull qwen2.5:1.5b-instruct`. Runs verify the full model digest and stop if the tag points to different content.

## Setup and pilot reproduction

Run from this directory with Python 3.12. On Windows, use `py -3.12` or the actual executable if `python` is an unusable Microsoft Store alias.

```sh
python qa.py prepare
```

For a fresh release checkout, use the vendored, byte-identical evaluator and locked data preparation:

```sh
python prepare_release.py
python qa.py doctor
python qa.py preflight
python run_formal.py --check-only
python -m unittest -v test_qa
python qa.py run --split dev --output runs/reproduce-pilot
python qa.py score --output runs/reproduce-pilot
```

`prepare` downloads public data and the SQuAD 1.1 scoring implementation distributed by Hugging Face, checks SHA-256 against `data_lock.json`, and reconstructs the same data. A first run without a lock creates it; the published repository must contain this lock. `doctor` records the environment. `preflight` checks lengths. `run` performs real retrieval and model calls. Output directories must be new to preserve earlier results.

To run only the annotated-source diagnostic with the current settings:

```sh
python qa.py run --split dev --conditions oracle --output runs/reproduce-oracle
```

Rescoring saved replies is not a full experiment rerun and makes no new model calls.

## Experimental rules

- Seed: `20261203`. The fixed corpus has 1,000 distinct passage bodies. Index records contain only IDs and text, without answers, questions, or article titles.
- Sampling uses public SQuAD 1.1 dev. Ten randomly selected articles supply 20 development questions; the remaining 38 supply 200 formal candidates. Articles are sampled in round-robin order from shuffled paragraph pools, with one random question per selected paragraph. No model outcomes or answer-difficulty filters are used.
- Splits are separated by article. Exact duplicate passage texts are removed; semantic near-duplicates may remain. Every selected question's source is included, with random distractors.
- BM25 lowercases and tokenizes with `[a-z0-9]+`, without stemming or stopword removal. `k1=1.5`, `b=0.75`; IDF is `log(1+(N-df+0.5)/(df+0.5))`. Query terms count once. Ties use ascending passage ID. Top 1/3/5 are prefixes of the same ranking.
- Each call receives the current question and selected passage bodies, without conversation history, references, scores, or other predictions. Only the diagnostic condition selects its passage using the annotated source.
- Conditions share system instructions, generation settings, and an answer/citation JSON structure. The schema restricts citations to supplied IDs or an empty string; reference labels do not constrain answers. Condition order rotates deterministically across questions.
- UTF-8 byte length supplies a conservative byte-BPE input-token bound, with template and output allowances. Oversized inputs are rejected, never silently clipped. Actual counts come from Ollama. Planned formal conditions also passed `formal_input_preflight.json`.
- Answers and citations are separate. Exact Match and token F1 use SQuAD normalization and the best score over human references. Invalid, missing, and output-limited responses score zero and remain in the denominator. No automatic answer repairs or retries are performed.
- Source recall checks whether the annotated paragraph was retrieved. Valid or source-matching citation IDs do not prove semantic support; manual citation review is separate.
- Calls preserve actual prompts, raw model text, retrieval rankings and scores, token usage, timing, and errors. Scored outputs and tables are generated from these records.
- A saved warmup is excluded from question-time averages. Caching, system load, and thermal effects influence latency; input tokens and measured time are reported separately.

The gate was specified before inference in `config.json`: annotated-source EM at least 80%, F1 at least 85%, with no invalid outputs or context rejections in the final pilot. Twenty questions establish feasibility, not the best retrieval count.

## Formal experiment and audit

The plan is `formal_plan.json`. Formal questions were held out from development and were not used to tune answers or prompts. The completed run used `run_formal.py` as a supervisor around the unchanged frozen `qa.py`. `runs/formal/console.log` contains English output, `status.json` records completion, and `completion_check.json` confirms complete coverage and standard scoring parity. The supervisor prevents automatic system sleep only while active and restores that request on exit. Manual sleep, closing its terminal, or closing Ollama can interrupt an active run. It does not implement automatic resume or automatic retries.

The supervisor also verifies the frozen runtime and model before starting. It changes no prompts, questions, generation options, or scoring rules. The launch receipt is `runs/formal-launch.json`. When reproducing into a fresh output directory, the underlying experiment and scoring commands are:

```sh
python qa.py run --split test --output runs/formal
python qa.py score --output runs/formal
```

The published repository already includes `runs/formal/`. For a **new full reproduction**, select a new directory instead:

```sh
python qa.py run --split test --output runs/reproduction
python qa.py score --output runs/reproduction
```

For an offline check of the preserved results after data preparation, use `python analyze_formal.py`. This does not call the model and is distinct from a full rerun. Never overwrite the archived formal predictions.

Keep the model, prompts, settings, corpus, and question IDs fixed. Preserve old results and document any implementation bug requiring a replacement run. Report paired differences and article-cluster uncertainty intervals. Small percentage differences alone do not establish significance.

Audit the saved pilot and regenerate the English report without model calls:

```sh
python audit_pilot.py --run runs/pilot-v3
python summarize_pilot.py
```

Earlier artifacts remain in `runs/pilot-oracle-v1/` and `runs/pilot-v2/`. The latter was stopped by the conservative context-length guard. These are not combined with final pilot scores.

## Sources, licensing, and limitations

- [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/), Rajpurkar et al.; data license: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). This project deduplicates, samples, and reorganizes public dev data. Derived data retains its attribution and license.
- [dev-v1.1.json](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json). Raw and prepared-file hashes are in `data_lock.json`.
- [SQuAD 1.1 scoring implementation distributed by Hugging Face](https://github.com/huggingface/evaluate/blob/main/metrics/squad/compute_score.py). Tests compare local metrics against it.
- [Ollama 0.5.10 API](https://github.com/ollama/ollama/blob/v0.5.10/docs/api.md) and [model release](https://ollama.com/library/qwen2.5:1.5b-instruct).

The model may have encountered this old public data during training. The no-passage baseline describes but cannot rule out this issue. Results apply to this subset, corpus, model, and settings. Word matching can undervalue paraphrases. Cross-hardware identity of outputs and timing is not guaranteed.

## Delivery status

Completed: environment inspection, minimal system, 20-question validation, the full formal run, integrity checks, paired article-cluster analysis, a disclosed provisional AI citation audit, and an English paper draft. The author must review the paper and citation judgments before submission. MP3 SQL remains separate and is excluded from this repository.

## Paper and upload materials

The paper source is `paper/content.json`, metadata is in `paper_metadata.json`, and the current PDF is named in `paper/build_record.json`. Optional report dependencies are pinned in `requirements-paper.txt`. Rebuild with `python build_paper.py` after installing those optional packages. Core experiments require only Python's standard library plus the separate Ollama runtime.

`python build_release.py` creates a clean upload directory and a matching source ZIP under `output/`. It includes runnable code, locked settings, preserved predictions, analyses, provenance/license files, figures, and the current author-review PDF. It excludes model weights, downloaded raw data, caches, temporary QA images, old drafts, unrelated course work, and the local removed-source review register.

Codex assisted with design, code, and writing. Predictions come from recorded local-model calls. The original Chinese handoff remains historical input; active documents and future report prose use English.

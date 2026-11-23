# script.py — parallel LLM runner for the ranking questions

Asks several OpenRouter models to rank the four policy options of every question in
`questions.csv`. Each question is one **independent** API call (fresh context, no history), repeated
over models and iterations, so the output is a distribution of rankings rather than a single answer.

For a non-technical walkthrough of what the numbers mean and which three commands you actually need,
read **[SUMMARY.md](SUMMARY.md)** instead.

---

## 1. Requirements

| Item | Version used | Notes |
|---|---|---|
| Python | 3.14.4 | 3.10+ is enough |
| `openai` | 3.18.0 | the OpenRouter endpoint is OpenAI-compatible |
| `psutil` | 7.2.2 | CPU/RAM readout and throttling |
| `tqdm` | 4.67.3 | progress bar |

```powershell
pip install openai psutil tqdm
```

The OpenRouter API key is read from a plain text file — one line, nothing else:

```
C:\Users\drago\Desktop\openrouter_key_dragos21.txt
```

## 2. Input: `questions.csv`

One row per question. Only these columns are read:

| Column | Used for |
|---|---|
| `Question` | the question number used in every output file and in `--question-number` |
| `Full question prompt` | sent to the model **verbatim**, exactly as written in the cell |
| `Option A` … `Option D` | the labels that letters A–D are translated back into in the results |

`Response format` and `Notes` are documentation for the human and are ignored by the script.

A model answer counts as valid only if it contains a JSON object with exactly the keys
`rank_1`–`rank_4` whose values are A, B, C and D, each appearing once. Code fences, surrounding
prose, lower-case letters, an extra commentary key and a `{"ranking": {...}}` wrapper are all
tolerated and cleaned up; anything else is recorded as invalid rather than silently dropped.

## 3. Quick start

```powershell
cd C:\Users\drago\Desktop\max-diff-article

python script.py --list-models                                            # what can be queried
python script.py --dry-run                                                # how big is the full run
python script.py --model openai/gpt-5-mini -q 1 2 --iterations 1           # 2 real calls, cents
python script.py --iterations 25                                           # the full study
```

## 4. Command line arguments

### Scope of the run

| Argument | Default | Meaning |
|---|---|---|
| `-m`, `--model` | all 14 | model ids, space **or** comma separated; `all` for the whole catalogue |
| `-q`, `--question-number`, `--question_number` | all | `1 3 5`, a range `1-6`, a mix `1,3,5-7`, or `all` |
| `--iterations` | 25 | how many times the whole question × model grid is repeated |
| `--temperature` | 0.7 | sampling temperature; `0` for the model's most likely ranking |
| `--max-tokens` | 2000 | token ceiling per answer |

### Speed and load

| Argument | Default | Meaning |
|---|---|---|
| `--max-parallel-models` | 14 | models in parallel |
| `--max-parallel-questions` | 4 | questions in parallel |
| `--cpu-limit` | 90 | CPU % above which parallelism is halved |
| `--ram-limit` | 90 | RAM % above which parallelism is halved |
| `--no-throttle` | off | never reduce parallelism |
| `--timeout` | 100 | seconds before one request is abandoned |
| `--max-retries` | 3 | attempts per call before it is recorded as failed |

The two parallel knobs multiply: `14 × 4 = 56` calls may be in flight at once. They are separate
only so the numbers stay meaningful — "all 14 models on 4 questions at a time".

### Paths, resume, output

| Argument | Default | Meaning |
|---|---|---|
| `--questions-file` | `.\questions.csv` | input CSV |
| `--results-dir` | `.\RESULTS` | where result files are written |
| `--logging-dir` | `.\LOGGING` | where log files are written |
| `--token-file` | `…\openrouter_key_dragos21.txt` | API key file |
| `--resume` | off | skip calls already listed in `RESULTS\checkpoint.json` |
| `--no-checkpoint` | off | do not read or write a checkpoint at all |
| `--check-models` | off | probe every model once and drop the ones that do not answer |
| `--list-models` | — | print the catalogue and exit |
| `--dry-run` | — | print the planned workload, make no API call |
| `--no-progress` | off | plain log lines instead of the bar (use when piping to a file) |
| `--verbose` | off | also print INFO log lines to the console |

## 5. Examples

```powershell
# What exists and what a run would cost before committing to it
python script.py --list-models
python script.py --dry-run
python script.py --dry-run --iterations 25 --model openai/gpt-5-mini,x-ai/grok-4

# Choose the questions file in PROMPTS: a bare name, a file name or a full path
python script.py --prompt questions_demo1 --iterations 1
python script.py --prompt questions_demo2.csv --question-number 1-6 --iterations 10

# Smoke test: one model, two questions, one repeat -> 2 calls
python script.py --model openai/gpt-5-mini --question-number 1 2 --iterations 1

# Pilot: every model once over all 12 questions -> 168 calls
python script.py --iterations 1

# Two cheap models, 10 repeats, deterministic answers
python script.py -m openai/gpt-5-mini,google/gemini-2.5-flash --iterations 10 --temperature 0

# First half of the questions only, 10 repeats
python script.py --question-number 1-6 --iterations 10

# The full study
python script.py --iterations 25

# Gentle on a busy laptop: 12 in flight, throttle earlier than usual
python script.py --iterations 25 --max-parallel-models 6 --max-parallel-questions 2 --cpu-limit 70 --ram-limit 80

# Continue a run that was interrupted or hit a rate-limit wall
python script.py --iterations 25 --resume

# Skip models that are no longer served before spending the real budget
python script.py --iterations 25 --check-models

# Unattended run with the full log on disk
python script.py --iterations 25 --no-progress --verbose > run.log 2>&1
```

## 6. The terminal dashboard

```
[2/3] Querying  47%|#########.........| 1974/4200 [12:03<13:34, 2.7call/s, / cpu 41% ram 63% live 38/56 ok 1902 bad 72]
```

| Field | Meaning |
|---|---|
| `[2/3] Querying` | stage: `[1/3] Preflight` (only with `--check-models`), `[2/3] Querying`, `[3/3] Finalising` |
| `1974/4200` | calls finished / calls planned, with elapsed and remaining time |
| `/ - \ |` | spinning character, repainted 5×/s — **if it stops moving the process is stuck, not merely slow** |
| `cpu` / `ram` | current machine load |
| `live 38/56` | calls in flight / the parallel limit in force right now |
| `ok` / `bad` | valid rankings / invalid-or-failed calls so far |

Warnings and errors scroll above the bar; the full INFO-level record goes to `LOGGING\LOG-<timestamp>.log`.

## 7. Throttling

A background thread samples CPU and RAM every 2 seconds. Above either limit the parallel ceiling is
**halved** (56 → 28 → 14 → 7 …, never below 1) and a warning is logged. Once both readings fall more
than 15 points below the limit, the ceiling climbs back one step at a time. The 15-point gap stops
the limit oscillating around the threshold.

Two practical notes:

- This workload is network-bound, so CPU rarely becomes the constraint — the throttle is a safety
  valve, not a routine brake.
- **RAM is the one that bites.** If the machine idles at ~84% RAM, the default `--ram-limit 90`
  is close by and other applications can trip it. Either close them or pass a higher
  `--ram-limit`; `--no-throttle` disables the mechanism entirely.

## 8. Output files

Every run creates **its own folder** named after the moment it started, and writes all of its files
inside it. `checkpoint.json` is the only file that stays at the `RESULTS\` root, because it is shared
across runs.

```
RESULTS\
    checkpoint.json              <- shared resume state, the only file at this level
    2026-11-05_22-23-33\         <- one folder per run
        RESULT.csv
        RESULT-LONG.csv
        RAW.jsonl
        INVALID.csv
        RUN-SUMMARY.json
    2026-11-05_23-41-07\
        ...
LOGGING\
    LOG-2026-11-05_22-23-33.log  <- logs stay here, named after the same timestamp
```

Nothing is ever overwritten: two runs starting inside the same second get `…-2`, `…-3` appended to
the folder name. All CSVs are UTF-8 with a BOM, which keeps Romanian diacritics intact when the file
is double-clicked into Excel.

Every file carries the same first eight columns, so the run's settings travel with each row:
`call_id`, `timestamp`, `iteration`, `question_number`, `provider`, `model`, `temperature`,
`temperature_applied`.

### `RESULT.csv` — one row per API call

The eight shared columns, then `valid_response`, `rank_1`…`rank_4` (the letters),
`rank_1_label`…`rank_4_label` (the option texts those letters stand for), `latency_seconds`,
`prompt_tokens`, `completion_tokens`, `error`.

### `RESULT-LONG.csv` — four rows per valid call

The eight shared columns, then `option_letter`, `option_text`, `rank`. This is the tidy shape for
modelling; it joins back to the wide file on `call_id`.

### Also written

| File | Contents |
|---|---|
| `RAW.jsonl` | one JSON line per call with the prompt, the untouched response, usage, latency and both temperature fields — the reproducibility record |
| `INVALID.csv` | only the calls that failed to parse or failed, with the raw text, for diagnosis |
| `RUN-SUMMARY.json` | the effective settings, totals, per-model success rates, duration, throttle events, and the folder it describes |
| `checkpoint.json` | resume state — at the `RESULTS\` root, shared by all runs |

Rows are flushed to disk as they arrive, so an interrupted run still leaves usable data.

### Temperature: requested versus applied

Not every model accepts a `temperature` — some reasoning models reject the parameter outright. Two
columns keep the two facts apart, so a run is never reported at a temperature that was not actually
in force:

| `temperature` | `temperature_applied` | Meaning |
|---|---|---|
| `0.7` | `0.7` | the value was sent and accepted |
| `0.7` | `not supported by model` | the model refused the parameter; the call was immediately resent without it and the provider's own default applied |
| `0.7` | *(empty)* | the call never got an answer, so what the model would have done is unknown |

The refusal is detected from the provider's error, remembered for that model, and the parameter is
dropped from its later calls — so one wasted request per model, not one per call. The affected models
are listed in `RUN-SUMMARY.json` under `temperature_not_supported`. `--check-models` discovers this
during the preflight instead, before the run proper starts.

## 9. Resume semantics

Each completed call is recorded as `model|qN|iM`. `--resume` skips those keys and queries only what
is left; without `--resume` the checkpoint is rewritten from scratch.

Only calls where the model actually **answered** are checkpointed — valid rankings and malformed
rankings alike, since both were paid for. Transport failures (timeout, rate limit, bad model id) are
deliberately **not** checkpointed, so `--resume` retries exactly those.

Ctrl+C stops accepting new calls, lets the in-flight ones finish, flushes every file and exits with
code 130. `--resume` then continues where it stopped.

Exit codes: `0` finished, `1` configuration or fatal error, `130` interrupted.

## 10. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ERROR: Token file not found` | wrong `--token-file` path, or the file was moved |
| `401` in the log | key is invalid or expired — regenerate it on openrouter.ai |
| `429` in the log | rate limited. The call is retried with backoff; if it persists, lower `--max-parallel-models` / `--max-parallel-questions`, then `--resume` |
| `400 ... is not a valid model ID` | the model was renamed or retired. Run `--check-models`, or remove it from the `MODELS` block at the top of `script.py` |
| `ResponseParsingError: Empty content` | reasoning models can spend the whole budget on internal reasoning. Raise `--max-tokens` |
| Many rows with `valid_response=false` | open the run folder's `INVALID.csv` and read the raw text — usually a model refusing or adding prose. Lower `--temperature`, or accept it and report the rate |
| The spinner has frozen | the process is genuinely stuck. Ctrl+C, then re-run with `--resume` |
| Throttling warnings on an idle machine | baseline RAM is already near 90%. Raise `--ram-limit` or close other applications |
| Garbled characters in Excel | open the CSV via *Data → From Text/CSV* and pick UTF-8, or read it in Python/R with `encoding="utf-8-sig"` |

## 11. Configuration in the file itself

Every default sits in one uppercase block at the top of `script.py` — paths, the `MODELS` catalogue
with its prices, the `questions.csv` column names, the answer contract, the request defaults, the
parallelism and throttling limits, and the output column lists. Change a default there and it
becomes the new default of the matching command line argument.

`script_original.py` is the untouched previous version (the news-publication rating study) kept for
reference.

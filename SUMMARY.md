# How to run the study, and why it is built this way

For readers who want to produce and interpret the data without reading any code.
The technical reference (every argument, every output column) is in [README.md](README.md).

---

## 1. What the script does

`questions.csv` holds 12 questions. Each shows four Romanian policy priorities, labelled A to D, and
asks the respondent to rank them from most to least important. The respondents here are 14 large
language models — GPT, Claude, Gemini, Grok, Mistral, DeepSeek, Qwen and others.

The script asks each model each question, repeats the exercise 25 times, and writes every answer to a
spreadsheet. That is **14 × 12 × 25 = 4,200 interviews**, run automatically.

The output is not "the answer" of a model. It is a **frequency distribution**: out of 25 attempts,
how often did this model put "Reducing poverty" first? That distribution is the measurement.

## 2. Three design choices worth knowing

**Each question is asked in a fresh conversation.** The models are never shown their earlier answers.
This matters for the same reason enumerators do not let a respondent overhear the previous interview:
if question 1 stayed in the context, the answer to question 2 would be anchored on it and the twelve
questions would stop being independent observations. The script therefore opens a new, empty
conversation for every single one of the 4,200 calls.

**Repetition is the point, not redundancy.** These models are not deterministic: ask the same
question twice and the answer can differ. One answer per model would be one draw from an unknown
distribution — unusable. Twenty-five draws let you report a share with a standard error, compare
models, and see which rankings are stable and which are near-coin-flips.

**Temperature controls how much variation each draw carries.** Think of it as the dial between "give
me your single most likely answer" and "answer the way you naturally would, with all its
variability". At `0` a model repeats almost the same ranking every time, which measures its modal
preference. The default `0.7` leaves the variation in, which is what you want if the object of study
is the distribution itself. Set it once for the whole study and report the value — it is a parameter
of your design, like a survey mode.

## 3. Running it

Open PowerShell and go to the project folder:

```powershell
cd C:\Users\drago\Desktop\max-diff-article
```

### Step 1 — see the size of the job (free, instant, no calls made)

```powershell
python script.py --dry-run
```

Prints how many models, questions and calls a full run involves. Nothing is sent anywhere.

### Step 2 — a two-call test (a fraction of a cent)

```powershell
python script.py --model openai/gpt-5-mini --question-number 1 2 --iterations 1
```

Confirms the API key works. It prints the folder it created inside `RESULTS`; open the
`RESULT.csv` in there and look at one row before going further.

### Step 3 — a pilot: every model, every question, once (168 calls, a few minutes)

```powershell
python script.py --iterations 1
```

This is the step worth never skipping. It tells you which models are still available, which ones
refuse to answer in the required format, and how long one full pass takes — before you commit the
budget for 25 passes.

### Step 4 — the full study

```powershell
python script.py --iterations 25
```

Expect roughly **30 to 90 minutes** and an API cost in the order of **$10–25**, depending on how
verbose the reasoning models are. The arithmetic behind that: 4,200 calls, each sending ~140 tokens
and receiving ~400, priced per million tokens — the exact prices per model are printed by
`python script.py --list-models`.

### If it stops before finishing

Nothing is lost. Press Ctrl+C whenever you like, or let a crash happen, then run:

```powershell
python script.py --iterations 25 --resume
```

Completed interviews are skipped and the run picks up where it stopped, so you never pay twice for
the same answer.

## 4. Watching it run

A single line at the bottom of the terminal reports everything:

```
[2/3] Querying  47%|#########.........| 1974/4200 [12:03<13:34, 2.7call/s, / cpu 41% ram 63% live 38/56 ok 1902 bad 72]
```

- `1974/4200` — interviews done out of planned, then time elapsed and time remaining.
- `/` — a character that spins five times a second. **It is the proof of life:** a slow run still
  spins, a frozen one does not. If it stops moving, press Ctrl+C and re-run with `--resume`.
- `cpu 41% ram 63%` — how hard your computer is working.
- `live 38/56` — 38 interviews happening simultaneously, out of 56 allowed right now.
- `ok 1902 bad 72` — usable answers versus answers that could not be read.

Running 56 interviews at once is what turns a 10-hour sequential job into a sub-hour one. If the
machine gets short of memory or processor, the script automatically **halves** how many run at once
until the load drops, then climbs back. You can keep working on the laptop while it runs.

## 5. Reading the results

Each run creates **its own folder** inside `RESULTS\`, named after the moment it started — for
example `RESULTS\2026-11-05_22-23-33\`. Everything that run produced is in there, so a run is never
mixed up with another one. (The single `checkpoint.json` sitting outside those folders is
bookkeeping — it is what makes `--resume` work. Leave it alone.)

Two files in the folder hold the data.

**`RESULT.csv` — one row per interview.** Use this to eyeball the data. The useful columns:

| Column | Reading |
|---|---|
| `question_number`, `iteration`, `model` | which interview this was |
| `rank_1` … `rank_4` | the ranking as letters, e.g. `A B D C` |
| `rank_1_label` … `rank_4_label` | the same ranking spelled out, e.g. `Reducing poverty` — no cross-referencing needed |
| `valid_response` | `true` if the answer was usable |
| `temperature` | the temperature you asked for in this run |
| `temperature_applied` | the temperature the model actually ran at — see below |

Both temperature columns appear in every result file, so each row carries the setting it was produced
under and no spreadsheet can be read out of context.

**`RESULT-LONG.csv` — four rows per interview, one per policy option.** Use this for analysis. It is
already in the tidy shape statistical software expects: one observation per row, with `option_text`
and the `rank` it received, so a share, a mean rank or a model fit is a single command in Stata, R,
SPSS or pandas. The two files link through `call_id` if you need both.

Three supporting files in the same folder: `RUN-SUMMARY.json` is the one-page record of the run
(settings, totals, success rate per model) — keep it, it is your methods paragraph. `INVALID.csv`
holds only the answers that could not be read, so you can see *why* a model failed rather than
guessing. `RAW.jsonl` stores every prompt and every untouched reply, which is what makes the study
reproducible and auditable by a referee.

### Why there are two temperature columns

A handful of models — typically the ones that "reason" before answering — do not let you set a
temperature at all. Rather than quietly reporting your requested 0.7 as if it had been honoured, the
script records what was asked for and what was actually used:

| `temperature` | `temperature_applied` | How to read it |
|---|---|---|
| `0.7` | `0.7` | the model ran at your setting |
| `0.7` | `not supported by model` | the model does not accept the setting; it answered at its own default. The answer is still valid data — just note in your methods that this model's variability was not under your control |
| `0.7` | *(empty)* | the call never came back, so there is nothing to say about it |

`RUN-SUMMARY.json` lists any such models under `temperature_not_supported`, which is the line to
quote in a footnote.

## 6. A note on data quality

Some calls will fail, and that is information rather than a defect. A model may refuse, wrap its
answer in commentary, or hit a rate limit. The script keeps the exact text in the run folder's `INVALID.csv` and
reports the success rate per model in the run summary.

Treat that rate as a result worth reporting: a model answering 24 of 25 times is a different
observation from one answering 11 of 25, and **a model whose failures are not random cannot be
compared naively with the others.** Check the success rates before interpreting the rankings.

## 7. The commands to remember

```powershell
python script.py --dry-run                                               # how big is this
python script.py --model openai/gpt-5-mini -q 1 2 --iterations 1         # does it work
python script.py --iterations 1                                          # pilot
python script.py --iterations 25                                         # the study
python script.py --iterations 25 --resume                                # continue after a stop
```

Everything else — choosing specific models, running half the questions, changing temperature,
limiting the load — is in [README.md](README.md) with a worked example for each.

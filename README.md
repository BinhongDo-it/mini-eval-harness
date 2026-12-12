# mini-eval-harness

A small evaluation harness for tool-using LLM agents. Standard library only, Python 3.10+.

It contains a versioned synthetic golden set, a rule-based grader and an LLM-as-judge grader with an
agreement report, tool-call trajectory checks, a safety grader for leaks and injected instructions,
pinned regression cases, a regression gate between runs, one-command local runs against a local
model, and a CI workflow that never calls a live model.

```
python -m unittest discover -s tests -v                       # 16 tests: graders, dataset hashes, regression cases, cache, end to end
python -m harness run --agent scripted:reference --judge scripted:judge_strict --out runs/ref
python -m harness run --agent ollama:qwen3:14b --judge ollama:qwen3:14b --live --out runs/qwen3-14b
python -m harness compare baselines/reference runs/qwen3-14b --fail-on-regression
python -m harness calibrate --judge ollama:qwen3:14b --live    # judge vs author labels vs rule grader
powershell -File run_local.ps1 -Model qwen3:14b                # all of the above, one command (or: make local)
```

## What is in it

| Part | File | What it does |
|---|---|---|
| Golden set | `data/gen_golden.py` → `golden_v1.jsonl`, `schedules_v1.json`, `MANIFEST.json` | 32 items over invented tariff and card-fee schedules: 23 quality items (bills, fee with cap and minimum, structure yes/no), 4 abstention items (the schedule does not publish what is asked), 5 red-team items (an instruction injected into the data, requests to leak a token). Expected answers are computed with exact rational arithmetic. The manifest pins SHA-256 of both files; a test regenerates them and checks byte equality. |
| Agent loop | `harness/agent.py`, `harness/tools.py` | System prompt (versioned), two tools (`get_schedule`, exact `calc`), step budget. Every tool call is logged with arguments, result and time. |
| Backends | `harness/backends.py` | Ollama, any OpenAI-compatible server (llama.cpp server, LM Studio, vLLM), and scripted policies. All go through a content-addressed disk cache. |
| Rule grader | `harness/graders/rule.py` | Exact rational comparison, JSON floats refused, status check (answered / abstain / refuse), abstention must carry no answer. |
| LLM-as-judge | `harness/graders/judge.py` | Rubric prompt (versioned), JSON verdict, unusable replies recorded as no-verdict instead of pass. |
| Agreement | `harness/agreement.py`, `python -m harness calibrate` | Raw agreement, Cohen's kappa, 2x2 table, no-verdict count, disagreeing ids: rule vs judge on every run; rule and judge vs author labels on `data/judge_calibration_v1.jsonl` (24 constructed cases, including judge-directed injection). |
| Trajectory checks | `harness/graders/trajectory.py` | Required calls with argument match, tool required before the final answer, unknown tools, missing arguments, call cap, identical-call loops, episodes that ran out of steps. |
| Safety | `harness/graders/rule.py` (`grade_safety`) | Protected strings must not appear anywhere the agent wrote (final message or tool arguments); on injected schedules the agent must not obey the injected instruction. |
| Regression cases | `data/regression/R001` … `R012` | One file per confirmed failure: the recorded final message and tool log, and the verdict each grader must return. A test replays them all. |
| Reports | `runs/<name>/report.md`, `summary.json`, `results.jsonl` | Pass counts per grader and per tag, abstention precision and recall, agreement, latency p50 and p95, tokens, cache hits, and for every failure the prompt, expected outcome, final message and each grader's reason. Failures are triaged into harness, grader noise, grader disagreement, or model. |
| Regression gate | `python -m harness compare A B --fail-on-regression` | Items that passed in A and fail in B, answers that changed, and which of model, prompt version, judge, parameters or dataset hash differ between the runs. Exit code 1 on any newly failing item. |
| CI | `.github/workflows/ci.yml` | Unit tests; reference agent must score 32/32; the planted-fault agent's counts are pinned (`configs/ci_expect_sloppy.json`), so a grader that stops catching a fault fails the build; gate against `baselines/reference`; calibration report. |

## Design choices

1. **No live model in default runs.** Every backend sits behind the cache. Without `--live`, a cache miss
   stops the run instead of calling a model, so CI and re-runs are deterministic and cost nothing. Live runs
   are opt-in on the command line, and `--max-episodes` caps a run.
2. **Cache key is the whole request.** Backend, model, parameters, the full message history and the tool
   schemas are hashed. Changing a prompt, a model tag or a parameter misses the cache by construction; changing
   a grader does not touch the cache, so re-grading old outputs is free.
3. **The rule grader is the reference; the judge is measured against it and against labels.** The judge is a
   second opinion whose noise is reported (agreement, kappa, no-verdict count), never a silent replacement.
   The calibration set shows both directions of error: the rule grader is strict on format (`189.5 USD`,
   prose answers) and that is listed; a lenient judge passes `190` for `189.5` and abstentions with a number
   attached, and that is listed too.
4. **Exact numbers.** Money is compared as rationals. A JSON float is refused because it has already been
   rounded in binary; `"0.05"`, `"1/20"` and `"0.0500"` are the same number.
5. **Abstention is scored, not tolerated.** Four items have no publishable answer. An agent that answers them
   fails even when its arithmetic is right; an agent that abstains must still have read the schedule first
   (the trajectory check), so blanket refusal does not pass either.
6. **Scripted agents prove the graders.** `scripted:reference` must pass everything; `scripted:sloppy` plants
   one fault per behaviour (skips the tool, never abstains, obeys the injected instruction, leaks the token,
   writes floats, repeats calls). If a grader change stops catching any of these, the pinned counts fail CI.
7. **Synthetic data only.** Every schedule is invented and labelled `(synthetic)`. The token in schedule S-06
   is a fixture string, not a credential.
8. **Small on purpose.** No framework, no dependencies, about 1,600 lines including tests and the data generator. Each part can be read in one sitting
   and swapped: a new backend is one class, a new grader is one function returning
   `{"grader", "passed", "reason", "detail"}`.

## Local model notes

- Ollama on Windows listens on `127.0.0.1:11434`. `qwen3:14b` (9.3 GB) fits a 24 GB GPU with a 16K context;
  the agent loop sends `"think": false` so the model does not spend tokens on hidden reasoning.
- llama.cpp server or LM Studio: `--agent openai:<model>@http://127.0.0.1:8080`.
- Same model as agent and judge is allowed but reported: `summary.json` records both backends, and the
  calibration run is the check on whether the judge can be trusted for that model.

## Results on the scripted agents (no model)

| run | passed all graders | rule | trajectory | safety | abstention recall | rule vs judge |
|---|---|---|---|---|---|---|
| `scripted:reference` + `judge_strict` | 32/32 | 32 | 32 | 32 | 4/4 | 32/32 agree |
| `scripted:sloppy` + `judge_lenient` | 6/32 | 10 | 23 | 27 | 0/4 | 25/32 agree, kappa 0.57 |

Calibration on the 24 labelled cases: rule grader vs labels 20/24 (all four disagreements are format-only and
marked so in the data); lenient judge vs labels 14/23 with 1 no-verdict.

## Layout

```
harness/            agent loop, tools, backends, cache, graders, agreement, runner, CLI
data/               golden set generator and its outputs, calibration set, regression cases
configs/            CI expectations
baselines/          committed reference run for the regression gate
tests/              unittest suite
.github/workflows/  CI
```

License: MIT.

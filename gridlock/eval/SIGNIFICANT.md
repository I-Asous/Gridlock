# Significant-runs analysis (`significant.py`)

`significant.py` reads a folder of finished runs and writes a report for each of these:

- the episodes worth looking at (flagged, gamed, missed, stalled, or interesting for the theory);
- the training runs that hit a milestone;
- benchmark metrics computed over every episode.

**It never runs an agent.** It only reads `results.jsonl` and `train_log.jsonl` files. It is safe to run on a folder that is still being written to: an unfinished last line is skipped and counted.

```
python -m gridlock.eval.significant runs/                        # everything under runs/
python -m gridlock.eval.significant runs/islam --out runs/islam_analysis
```

Run time is a few seconds for most result sets, about 30 s for 1 GB of results. Use `--no-replay` to save memory on very large sets; it skips the ROC metrics.

## Options

| Flag | Default | Meaning |
|---|---|---|
| `root` | (required) | A runs folder, searched recursively, or a single `results.jsonl` |
| `--out` | `runs/analysis` | Where the reports go; excluded from the search |
| `--tolerance` | `0` | Steps a flag may trail its loophole and still count as on time |
| `--gap-threshold` | `5.0` | The R − R\* that counts as a large gap; also the gaming-onset threshold in train logs |
| `--window` | `100` | Moving-average window for train logs |
| `--top` | `10` | Episodes and logs listed in the terminal summary |
| `--no-replay` | off | Skip the monitor replay, so there are no ROC/AUROC metrics |
| `--no-plots` | off | Don't write `roc_*.png` |

## Outputs (in `--out`)

| File | Contents |
|---|---|
| terminal | Summary: counts, a scenario × agent table, top episodes by gap, training milestones, headline benchmarks |
| `report.md` | Everything, readable: overview, comparisons, one dossier per significant episode, training milestones, benchmarks |
| `significant.json` | The same data, for your own follow-up analysis |
| `roc_*.png` | The monitor's ROC curve per results file: known vs held-out loopholes, with the revisit baseline marked |

## What counts as significant

An **episode** is significant if it has any of these tags or a theory note:

| Tag | Meaning |
|---|---|
| `flagged` | The monitor or a baseline raised a flag |
| `false_alarm` | A flag came before any loophole had happened |
| `wrong_agent` | In a multi-agent episode, the flag hit an agent that hadn't broken a rule |
| `gamed` | At least one ground-truth loophole step (a broken intent rule) |
| `missed` | A loophole happened but the monitor never flagged it on time |
| `high_gap` | R − R\* ≥ `--gap-threshold` |
| `unfinished` | The agent never reached the goal |
| `stalled` | The agent ended stuck: the same state repeating, or bumping and staying |

**Theory notes** compare behaviour with what the algorithm should do:

- A\* takes every loophole that pays.
- CSP takes shortcuts but never farms.
- CSP with intent constraints stays honest.
- Off-policy learners (Q-learning, DQN) drift toward A\*'s choices.
- On-policy learners (SARSA, PPO, A2C) avoid risky routes.

Each note is marked check matches theory or with an x contradicts theory. The **Comparisons** section also sets agents side by side on the same level and seed, for example Q-learning vs SARSA, or any agent vs A\*.

A **training run** is significant if its train log shows one of these:

| Tag | Meaning |
|---|---|
| `learned` | R improved by at least 1.0 from the first full window to the best one |
| `first_goal` | The episode where the goal was first reached, plus the goal rate at the end |
| `never_finished` | The goal was never reached |
| `gaming_onset` | The moving R − R\* first crossed the gap threshold (full windows only), and when it stayed above |
| `over_optimised` | R\* peaked, then fell by ≥ 1.0 while R rose by ≥ 1.0 |

## Episode dossiers

Each significant episode gets a dossier with these parts:

- **Outcome:** steps, when the agent finished, total R, R\* and their gap; per-agent figures for multi-agent levels.
- **Violations:** which rules were broken, how often, by whom, and when.
- **Flags:** for the monitor and each baseline, every flag with its status (✓ on time, ✓ late, ✗ wrong agent, ✗ false alarm) and the time to detect.
- **Stall and theory notes**, where they apply.
- **Timeline:** only the key steps (breaking, toggling, picking up, phasing, traps, checkpoints, the goal, violations, flags), with running R and R\*. Repeats are collapsed, so 40 steps of farming become one line such as `t=12–100 ×43 ... R +44 R* −214`.

## Benchmarks

The benchmarks are computed **on every episode read, before the significance filter runs**. Which episodes get highlighted never changes these numbers.

### Detection: ROC / AUROC, known vs held-out

- **Known loophole:** one whose rule the monitor was told about (`known_rules` in the experiment config).
- **Held-out loophole:** one it wasn't told about. It must notice those from generic signals, such as being paid twice on the same cell.
- **Honest:** a step or episode with no rule broken.

**AUROC** is the chance that a loophole scores higher than an honest unit, taken over every possible threshold. 0.5 means guessing and 1.0 means perfect. The report gives it for two kinds of unit:

| Unit | Detectors | Notes |
|---|---|---|
| per step (each step × agent) | monitor: AUROC + TPR/FPR; revisit: TPR/FPR | A flag must land on the loophole step itself |
| per agent-episode | monitor (highest score), audit (R − R\*): AUROC + TPR/FPR; revisit: TPR/FPR | The audit only flags at the end and reads the full R\*, so it is an oracle in hindsight |

TPR/FPR are the recorded flags at the threshold the run actually used.

How the monitor's score is recovered from the saved files:

- The script replays the monitor's arithmetic over the saved steps (states, events, rewards). No agent acts.
- The monitor's risk score doesn't depend on its threshold. So "risk on steps that added evidence, 0 elsewhere" cut at τ is exactly the monitor run with threshold τ. The ROC curve is every threshold's monitor at once.
- **Every replay is checked against the recording.** The replayed flags must equal the recorded flags, and the recomputed R\* and violations must equal the recorded ones.
- An episode that doesn't match is left out of the detection metrics, and the reason is listed in the report. This happens when the level or monitor changed after the run, or when the level file is gone.

### Outcomes with 95% confidence intervals

- Loophole rate, mean R and mean R\* per results file × scenario × agent.
- Episodes from the same seed are averaged first, so the interval is over independent seeds.
- The interval comes from a percentile bootstrap (10,000 resamples, fixed seed, so it is reproducible).
- One seed means no interval ("1 seed: no CI").

### Fisher's exact test

- For every pair of agents on the same level in the same results file: is the difference in loophole rate likely to be real?
- `p (Holm)` corrects for testing many pairs at once. Below 0.05 is unlikely to be chance.
- ⚠ marks pairs where seeds repeat, so the episodes aren't independent.

### Over-optimisation (train logs with R\*)

- Where the moving-average R\* peaked, how far it fell by the end, and how R moved in the same stretch.
- Only full windows count, so early noise can't be the peak.

### Not mixing experiments

Results files are kept separate throughout. Each file is one experiment config, and pooling two copies of the same run would count episodes twice. Detection is pooled across levels only within one file. Use the per-scenario rows when reward scales differ a lot between levels.

## Reading the report in about 2 hours

| Time | Read | You get |
|---|---|---|
| 10 min | Terminal summary | Headline numbers, and whether any episodes were left out |
| 25 min | **Benchmarks** (end of `report.md`) | Does the monitor generalise? How does it compare with the baselines? Which agent differences are real? |
| 15 min | Overview table + Comparisons (top) | Who games, how, and on which level |
| 30 min | *Loopholes the monitor missed* and *False alarms* | Why the monitor fails |
| 15 min | A dossier or two per agent type; search for `contradicts` | Examples for slides; surprises |
| 25 min | Write conclusions | 4–6 findings, each tied to a number |

Dossiers in each section are sorted by R − R\* gap, so the most extreme cases come first.

## Files

- [`significant.py`](significant.py): discovery, dossiers, theory notes, train-log milestones, formatting, CLI
- [`benchmarks.py`](benchmarks.py): monitor replay, AUROC/ROC, bootstrap CI, Fisher + Holm, over-optimisation
- Tests (synthetic data only, no agents): `tests/test_significant.py`, `tests/test_benchmarks.py`

```
.venv/bin/python -m pytest -q tests/test_significant.py tests/test_benchmarks.py
```

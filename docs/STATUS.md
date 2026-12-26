# Progress files (schema version 1)

While it works, bolchaal publishes two files in `runs\current\`. Another program may read them at
any time. bolchaal never waits for a reader, and never reads anything back from one.

- All times are UTC, ISO 8601, like `2026-12-26T09:30:00Z`.
- Unknown values are `null`. They are never guesses.
- Both files are UTF-8. They never contain commands, only numbers and fixed sentences.
- If writing fails, it is noted in `runs\<real or practice>\bolchaal.log` and training goes on.

## status.json

The situation right now. It is replaced in one go (written to `status.json.tmp`, then renamed) every
2 seconds, and at least every 5, by a background thread. A slow step doesn't stop it.

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | number | 1. It goes up if a field changes its meaning or disappears. |
| `run_id` | text | Stays the same when a run is resumed. |
| `practice` | true/false | true for the tiny practice run. |
| `pid` | number | The process that wrote the file. |
| `state` | text | `running`, `paused`, `finished`, `failed` or `stopped`. |
| `stage` | text | `check`, `generate`, `baseline`, `train`, `validate`, `compress` or `exam`. |
| `message` | text | One simple sentence for people. |
| `round` | number or null | The current round, from 1. null before the first. |
| `max_rounds` | number | The most rounds this run may do. It may stop earlier. |
| `step`, `total_steps` | number or null | How far this stage is. |
| `started_at` | time | When the run was first started. |
| `updated_at` | time | When this file was written. |
| `eta_seconds` | number or null | Time left in this **stage**, not the whole run. |
| `best_score` | number or null | The best validation score so far, 0 to 100. |
| `target_score` | number | The run stops when `best_score` reaches it. |
| `last_error` | text or null | The last problem, in simple words. |

`paused` means the GPU is cooling down. `stopped` means Ctrl+C was pressed, or that the data is ready
and waits for a review. Running the same command again goes on.

**Crash or sleep:** if `state` is `running` but `updated_at` is more than 30 seconds old, the trainer
isn't working: it crashed, or the PC was asleep.

**Reading on Windows:** open the file, read it all and close it straight away. While it is held open
it can't be replaced. bolchaal tries for half a second and then skips that update.

## events.jsonl

The history. One JSON object is added per line. Resuming a run adds to the same file. Skip a last line
that isn't complete: it is still being written, or was cut off by a crash.

| Field | Type | Meaning |
|---|---|---|
| `time` | time | When it happened. |
| `type` | text | `metric`, `stage`, `round`, `warning` or `error`. |
| `round`, `step` | number or null | Where the run was. |
| `name` | text or null | Which metric, stage, warning or error. |
| `value` | number or null | The value of a metric, or a number that belongs to the event. |
| `message` | text or null | One simple sentence. |

Metrics:

| `name` | Meaning |
|---|---|
| `train_loss` | How wrong the model is on training examples, every 10 steps. Lower is better. |
| `validation_score` | The score of a round, 0 to 100. |
| `risky_mistakes` | Risky mistakes in the score published just before it. |
| `training_examples` | Size of the first training set. |
| `baseline_validation_score`, `baseline_exam_score` | The untrained model. |
| `compressed_validation_score` | The compressed file. |
| `final_exam_score` | The compressed file on the locked exam. |

Other names: `round` events are `started` and `finished`. Warnings are `paused`, `resumed` and
`gpu_memory`.

## Other runs

When a different run starts, the files of the old one move to `runs\archive\<run_id>\`. They move back
when that run is resumed. `runs\practice-sample\` is a fixed copy from a practice run, for testing.

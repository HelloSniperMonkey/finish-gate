# finish-gate

An agent harness for [Physical-Engineering's Last Exam](https://github.com/google-research/ple). The model may only end a run after its deliverables pass a gate.

```
task ──> Worker loop ──(reply without a tool call)──> gate
           ^   |                                        1. contract declared? (deliverable paths + binding requirements)
           |   bash, read/write/edit_file,              2. filecheck.py in the task container: exists, changed, opens, no blanks
           |   view_page, MCP tools                     3. Reviewer: new context, sees only the task and the files
           └──────────── problems found ────────────────┘   └─> done
```

| File | Purpose |
|---|---|
| `harness.py` | Worker, gate, reviewer, `view_page` (PDF and image zoom), contract that survives context compaction, unsaved-work reminders |
| `filecheck.py` | Structural checks for docx, xlsx, pdf, ifc, dxf, json, csv, py and zip. Standard library only |
| `core.py` | Model loop, streaming, retries and compaction. Modified from the kit's `custom-openai` sample |
| `taskbridge.py` | The kit's protocol implementation, unmodified |

## Settings (`env` in `submission.yaml`)

| Variable | Default | Effect |
|---|---|---|
| `GATE` | `1` | `0` turns off the contract, gate, reminders and review (the ablation baseline) |
| `REVIEW_ROUNDS` | `1` | Fresh-context reviews per task; each may use up to 20% of the time left |
| `VISION` | `1` | Offers `view_page`; switches itself off if the endpoint refuses pictures |
| `COMPACT_AT_TOKENS`, `MAX_OUTPUT_TOKENS`, `REASONING_EFFORT` | see `core.py` | Context and cost limits |

## Reproduce

From a clone of the competition kit, with this repository beside it:

```bash
uv run python -m kit check ../finish-gate --env-file local.env
uv run python eval/run.py ../finish-gate --env-file local.env
uv run python -m kit artifacts ../finish-gate
```

Unit tests need no model: `MODEL_NAME=fake MODEL_BASE_URL=http://127.0.0.1:1 python -m pytest tests`.

Licensed under Apache-2.0.

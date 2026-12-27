# Hermes Muse MoA

A synchronous text provider for Hermes Mixture of Agents (MoA). It runs the official Muse Code CLI and translates structured output into chat completions or function proposals. This is an **opt-in 0.4.1 release candidate**, not a replacement for Muse Bridge. Checking out this repository does not install anything.

## What's here

- `muse_moa/` — the provider (`muse-moa`, `exec://muse-moa/0.4.1`). The version in this local process URI separates cached MoA clients across upgrades; keep it aligned with `plugin.yaml`. It accepts tool schemas and validates proposals; it does **not** authorize or execute them. The caller retains those responsibilities.
- `ask.py` and `muse-chat` — a one-shot runner that configures a temporary MoA preset inside its own process. Do not import this runner into a shared server.
- `host.py` — the runner's separate document gate. Only supplied text snapshots are accessible via Hermes `read_file`. It checks call IDs, records claims and receipts in a temporary SQLite ledger, and allows one read per label. An interrupted job is not resumed.
- `normal_test.py`, `host_test.py`, `cap.py`, `check.py` — local tests and optional live checks. Benchmark inputs, generated results and account state aren't included.

## Using the installed plugin

The plugin is just the two files in `muse_moa/`. The diagnostic scripts and the standalone host are **not** plugins. In the default Hermes home, the provider lives at `~/.hermes/plugins/model-providers/muse-moa/`. It requires the in-process loader. Do not weaken an isolation policy or enable tool overrides to load it.

For a configured installation, check `hermes plugins doctor --ci model-providers/muse-moa` and `hermes moa list` first. The optional presets on the original Mac are `muse-ember`, `muse-spark` and `muse-wonder`, each with one Z.AI GLM 5.3 advisor per turn. They live in Hermes, not in this repository. Confirm the exact actors and references before making a live call; a bare `/moa` selects the user's existing default, not necessarily Muse.

```bash
# Direct provider, then an explicitly configured named mixture. These use quota.
hermes chat --oneshot --provider muse-moa -m muse-ember-1.1 -q 'Return only: ready'
hermes chat --oneshot --provider moa -m muse-wonder -q 'Compare two ways to schedule a daily backup. No tools.'
```

A live plugin reload can leave cached auxiliary clients active for existing routes. The version in `BASE` distinguishes new clients once the MoA slot refreshes. Use a new session and test a real gateway turn with the named preset. A successful import, a standalone test, or a direct provider response alone cannot validate the gateway's streaming MoA path.

## Run without installing

Use a configured Mac with the default Hermes checkout at `~/.hermes/hermes-agent`, its `venv`, writable `~/.hermes/cache/scratch`, a signed-in Muse CLI and an available advisor route. The runner refuses a configured fallback chain. Don't change live settings just to run a test.

```bash
./muse-chat ops < example.json
```

This uses remote model accounts. Only supply text suitable for the actor and advisors. The example compares a 200 ms baseline to a 150 ms proposal (50 ms or 25% lower). The output includes the actor, advisors, document labels read and answer.

| Lane | Muse actor | Advisors |
|---|---|---|
| `ops` | Ember | GLM 5.3 |
| `spark` | Spark | GLM 5.3 |
| `wonder` | Wonder Full | GLM 5.3 |
| `ideas` | Spark | Neon |
| `design` | Spark | GLM 5.4 and Sol |
| `style` | Wonder Full | Sol |

Input is one JSON object containing a `task` and optionally a `documents` object of up to four label/text pairs. Use short lowercase identifiers beginning with a letter, not file paths. Task and each document are limited to 6,000 UTF-8 bytes; use LF line endings and at most 120 lines per document. Temporary snapshots do not prevent upstream or Hermes logging. Do not submit secrets.

## Check locally

From the repository root, without making live model requests:

```bash
PY="$HOME/.hermes/hermes-agent/venv/bin/python"
"$PY" -B "$PWD/host_test.py" -v
"$PY" -B "$PWD/stream_test.py" -v
"$PY" -B "$PWD/cap.py" offline
hermes plugins validate "$PWD/muse_moa"
```

`host_test.py` includes the provider contract tests. `cap.py offline` reports loaded tool definitions, serialized size and a list of failures; an empty list is expected. Schema acceptance does **not** mean the functions were executed. Optional `stream_test.py --live` checks text and a tool proposal using a real Muse subscription. `cap.py 0`, `1`, `2` use live Ember, Spark and Wonder Full. `check.py cancel` starts and cancels a child. `check.py pair ops wonder` makes overlapping live requests. Use the same interpreter and absolute script paths as above.

## Compatibility and boundaries

Tested with Hermes revision `8da856697f53`, Python 3.11.16, `openai` 2.24.0 and `jsonschema` 4.26.0 in the Hermes environment. The provider verifies the SHA-256 of `~/.local/bin/muse-bin-1.5.5-R11585.1` before each call. A different binary must be separately qualified. No binary or credentials are distributed.

Each call uses a fresh workspace, an empty preset, the read-only permission profile and structured output. Shell, writes, web tools, reminders and user input are disabled. Unexpected CLI events, mismatched routes and invalid proposals fail closed. This is application-level control, not independent OS containment. Never replay a denied native operation through this provider.

The provider requires in-process plugin loading. It is text-only. For a streaming request, the provider returns a single SDK chunk **after** validating the complete answer or tool proposal. This supports the Hermes MoA gateway without exposing partial tool arguments. It is not incremental token streaming. It supports local object schemas without references, one proposal per completion, at most 128 functions, a 120,000-byte serialized prompt and a 64,000-byte decision. No image input, parallel call generation, token accounting or guaranteed sampling/output-token control. The standalone runner is not a production gateway test. Keep ordinary host approvals in force and treat broader tool execution as unqualified.

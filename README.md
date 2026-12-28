# Hermes Muse MoA 0.5.2

A synchronous text provider for Hermes and Mixture of Agents (MoA). Ember, Spark and Wonder Full can act or advise through the signed-in Muse Code CLI. The model can propose one function per completion. **Only the calling host can authorize and execute it.** This does not grant native Muse MCP permissions.

The qualification target is short or bounded text and approved read-only tool loops on the original Mac. This is not an OS sandbox, a blanket replacement for other providers, or approval for unattended writes. Checking out the project does not install anything.

Version 0.5.2 doubles the complete prompt budget from 256 KiB to 512 KiB for Ember, Spark and Wonder Full. It retains the 0.5.1 validation and cancellation fixes. Do not install the withdrawn 0.5.0 candidate.

## Installed use

```bash
hermes plugins doctor --ci model-providers/muse-moa
hermes plugins doctor --ci muse-moa-guard
"$HOME/.hermes/hermes-agent/venv/bin/python" -B "$PWD/check.py" status
hermes moa list
# Explicit calls below consume subscription quota.
hermes chat --oneshot --provider muse-moa -m muse-ember-1.1 -q 'Return only: ready'
hermes chat --oneshot --provider moa -m muse-wonder -q 'Compare two ways to schedule a daily backup. No tools.'
```

The optional `muse-ember`, `muse-spark` and `muse-wonder` presets on the original Mac use `muse-moa:muse-ember-1.1`, `muse-moa:muse-spark-1.3` and `muse-moa:muse-wonder-full-1.0`, respectively. Each has one `zai:glm-5.3` advisor per user turn. Presets are not installed by this repo. The `muse` alias and `muse-code-exec` are separate routes. A bare `/moa` need not select one of these presets.

## Install both components

This build targets Hermes revision `8da856697f53` in **in-process** mode on macOS. It uses Python 3.14.9 with OpenAI SDK 2.54.0 and jsonschema 4.26.0. Client-only tests also run on Python 3.11.16 with SDK 2.24.0. Hermes bootstrap can relaunch a venv command on another interpreter. The pinned executable is `~/.local/bin/muse-bin-1.5.5-R11585.1`; the provider verifies its SHA-256 on every launch. No binary, token, config or benchmark input is distributed. A CLI or runtime update requires requalification. Do not weaken plugin isolation, sandboxing or approvals to run this build.

| Source directory | Destination relative to the intended Hermes home | Purpose |
|---|---|---|
| `muse_moa_guard/` | `plugins/muse-moa-guard/` | One `transform_api_error_classification` hook, no tools. Only checks the virtual `moa` provider and a typed Muse abort marker. No prompt, error body or credential is read or logged by the hook. |
| `muse_moa/` | `plugins/model-providers/muse-moa/` | Process transport, schemas, prompt budget and SDK adapter. **Copy the entire directory**; two files are no longer sufficient. |

Run `check.py status` from the matching release directory after installation. It verifies the on-disk pair, loaded provider, CLI pin and both no-replay classifiers in a fresh process; a live gateway is a separate check. Validate both source directories and run the offline checks below. Enable `muse-moa-guard` first with `hermes plugins enable muse-moa-guard`, then install the complete provider and enable `model-providers/muse-moa` if needed. Do not grant any tool overrides. Verify both with Plugin Doctor. Keep a backup outside plugin discovery; on upgrade replace the complete provider directory together, not file by file. Do not enable a second copy at a different plugin path. Restore the prior complete directory to roll back; disable the guard only after no active route needs it.

The guard is required for native MoA: Hermes classifies outer failures under `moa`, not the actor. The direct classifier and hook both stop retries, fallback, credential rotation and resend without streaming for terminal adapter aborts. They do not change the host's authorization decision. There is no cross-request deduplication or guarantee against manual resubmission. Validate with the actual host after every upgrade. Do not rely on plugin discovery alone: hot reloads can retain the old route until the MoA slot cache expires. Confirm `exec://muse-moa/0.5.2` on a new session. The URI is a versioned local client identity, not a network endpoint.

## Request and process contract

- Tools are local object schemas, without schema references. Arguments are closed by default. A root `additionalProperties` contract or exact-object `const`/`enum` is honored as supplied. Otherwise the adapter closes the argument object after evaluating composition, allowing fields declared in valid branches. A positive branch evaluating that same object cannot open it with `additionalProperties` or `unevaluatedProperties` set to `true` or a schema. This rule also covers conditionals and dependencies, and an open root `unevaluatedProperties` is rejected. Unsupported catalogs fail before actor inference. Nested values, array items, literals and response schemas keep their own contracts. Tool choice is enforced both in the generated CLI schema and on the returned decision.
- Only common closed function schemas use the compact `[description, properties, required]` representation. Other definitions retain their full schemas. No descriptions, instructions, messages, tool receipts or advisor blocks are silently dropped. The full menu and transcript must fit together. **524,288 UTF-8 bytes** is the exact serialized prompt ceiling. It includes instructions, JSON escaping, the projected tool catalog, history, receipts and advice. The provider reports a **131,072-token planning hint** to Hermes (four bytes per token); this is not a tokenizer guarantee or a claim about the underlying service window. Model-side token limits and the request deadline can still apply first. The adapter never truncates or summarizes history to fit; direct MoA callers must manage their own history. The separate document runner input limits below are unchanged. If the request does not fit, reduce the toolset or shorten the conversation. The actor fails locally before launch; this cannot undo a separate advisor request that Hermes already dispatched.
- At most 128 functions, 64,000 decision bytes and 4,000,000 CLI stdout bytes. Numeric and HTTPX read timeouts use a 100 s default and a 120 s cap. The deadline includes preparation, the process and validation; local filesystem work, launch and cleanup are not hard real-time operations. Excess output is refused during reads. The owner terminates its dedicated process group on interruption, closes stdout and bounds its wait. An OS-delayed wait can pass to a background reaper.
- `Client.cancel()` targets one unambiguous in-flight call and leaves the client reusable. On a shared client use one `threading.Event` per `create(cancel_event=...)` and set only the desired event. `close()` retires the client, signals all requests and gives other threads a bounded cleanup interval. It cannot force a caller's thread to stop. The provider polls the Hermes SDK's thread interrupt flag; an outer UI cancellation is only visible if the host propagates it.
- One streamed SDK chunk is released only after complete CLI, route, command, usage and schema checks. That is buffered compatibility, not incremental token streaming. Malformed, mixed-command, repeated-call, tool and approval events fail closed. The CLI runs in a fresh private directory with the read-only profile, empty preset, disabled shell, writes, web tools, reminders and user input. The child receives a minimal environment, not the host's API keys. CLI restrictions and post-exit workspace checks are not independent OS containment.
- Text only. No parallel proposal generation, image input, guaranteed sampling/output-token control or billing-grade usage reporting. Operators must independently validate tool results and permissions. Never replay a denied native operation through another route.

## Optional one-shot document runner

This is separate from the gateway. `ask.py` sets a temporary preset inside one process; do not import it into a shared server. `host.py` uses per-run SQLite claims and receipt hashes. Interrupted jobs are not resumable. Use a configured Mac with the default Hermes checkout at `~/.hermes/hermes-agent`, its `venv`, writable `~/.hermes/cache/scratch`, a signed-in Muse CLI and an available advisor route. The runner refuses a configured fallback chain. Don't change live settings just to run a test.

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

Pass one JSON object (at most 65,536 bytes) with a nonblank `task` and optionally `documents`, a mapping of up to four labels to nonblank text. Labels must match `[a-z][a-z0-9_]{0,23}`; `final`, `fixture`, `read_file`, `terminal` and `write_file` are reserved. A label is not a filesystem path.

- The task and each document allow at most 6,000 UTF-8 bytes. Use LF line endings. Tab and LF are the only permitted C0/C1 controls; DEL, NEL and Unicode line/paragraph separators are rejected. Documents must not begin with a BOM.
- Each document allows at most 120 LF-delimited lines and 2,000 Unicode code points per line. One trailing LF does not add a line and is removed from the receipt. The reader rejects partial or truncated results rather than forwarding them.
- Prepared advisor text is separate from the task and document snapshots. It may contain CRLF and Unicode line breaks, but the transcript must preserve that text exactly. Blank guidance, lone carriage returns and other disallowed controls stop the runner before it calls the actor.
- Only explicitly supplied snapshots are available. The ledger binds the issued call ID, label, argument and receipt hash to the task, in order. One successful claim consumes the label even when the read subsequently fails. The runner assumes a trusted, owner-private directory. Identity checks before and after dispatch are not a sandbox against a hostile same-user process. Temporary snapshots do not prevent upstream or Hermes logging. Do not submit secrets.

## Verification

From this directory on the qualified Hermes installation. The following checks are offline with respect to inference. The replay tests create disposable homes, deny outbound calls and exercise real Hermes error recovery with controlled failures. They do not send prompts to a model. The tests are written for the pinned Hermes interfaces; run in a fresh process outside other sessions.

```bash
set -eu
PY="$HOME/.hermes/hermes-agent/venv/bin/python"
for suite in host stream process protocol budget diagnostics; do
  "$PY" -B "$PWD/${suite}_test.py" -v
done
for route in direct moa progress moa-progress; do
  "$PY" -B "$PWD/replay_check.py" "$route"
done
"$PY" -B "$PWD/cap.py" offline
hermes plugins validate "$PWD/muse_moa_guard"
hermes plugins validate "$PWD/muse_moa"
```

`cap.py offline` must return zero with a nonempty, individually and jointly valid inventory. Its byte counts are for that process's tool catalog and a single simple user message, not your session's remaining context. It never executes any of the listed functions. `host_test.py` includes the basic provider tests. Live stream checks are skipped unless requested.

Each `check.py pair` trial has a 225-second deadline shared with its own runner. The parent rejects late answers and propagates interruption to both trials. On expiry or interruption it allows three seconds for cleanup, then kills an unresponsive runner and bounds its wait. The paired runner also checks its original parent after startup. Standalone `muse-chat` has no whole-task deadline. In both modes one SIGINT or SIGTERM requests cooperative cancellation of the synchronous actor so the provider can reap its Muse process group. An advisor already waiting on a network request may take longer to return. A repeated signal can force termination. This cannot retract a remote request or guarantee cleanup if the runner is frozen or forcibly killed.

**Optional live checks** (use subscription quota): `stream_test.py --live` checks a text reply and one proposal without executing it. `cap.py 0`, `1`, `2` exercise history, structured output and automatic and forced tool selection on Ember, Spark and Wonder Full. `check.py cancel` starts and cancels one request. `check.py pair ops wonder` runs two independent one-shot document trials. Invoke these scripts via the interpreter and absolute paths shown above. For gateway verification, check a real named preset, actor identity, advisor participation, matched IDs and a fresh file-only value. A direct client test is not gateway evidence.

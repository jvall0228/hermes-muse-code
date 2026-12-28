# Muse Code provider for Hermes

**Public beta:** v0.6.1 was tested on one Apple Silicon Mac. Intel Macs, other CLI builds, and live gateway deployments are not qualified for this beta. Start with the direct text smoke test below.

Use Muse Ember, Spark, and Wonder Full in Hermes through your signed-in Muse Code CLI. Select the provider directly in Hermes; **Mixture of Agents (MoA) is optional.** The installed provider ID is `muse-code`; it is distinct from the older `muse-code-exec` bridge and any local `muse` alias.

The provider supports text chat and one Hermes tool proposal per completion. **Hermes authorizes and executes tools, not Muse Code.** This release was tested for bounded text and approved read-only workflows on Apple Silicon. It does not grant native Muse MCP permissions or provide an independent OS sandbox.

## Try it directly

After [installing both components](#install-both-components), verify the installation and try a text reply. No preset or advisor account is needed. Use a non-sensitive prompt: your prompt, provided conversation history, tool descriptions, and any tool results the host sends back may go to Meta. Hermes may also retain its own session history. The adapter sets Muse Code contributor mode off, but this does not establish a retention or privacy guarantee.

```bash
hermes plugins doctor --ci model-providers/muse-code
hermes plugins doctor --ci muse-code-guard
"$HOME/.hermes/hermes-agent/venv/bin/python" -B "$PWD/check.py" status
# This request uses your Muse Code account's quota or billing route.
hermes chat --oneshot --provider muse-code -m muse-ember-1.1 -q 'Return only: ready'
```

Also available: `muse-spark-1.3` and `muse-wonder-full-1.0`.

## Install both components

This build targets Hermes revision `8da856697f53` in **in-process** mode on Apple Silicon macOS. It uses Python 3.14.9 with OpenAI SDK 2.54.0 and jsonschema 4.26.0. Client-only tests also run on Python 3.11.16 with SDK 2.24.0. Hermes bootstrap can relaunch a venv command on another interpreter.

Install Muse Code from [Meta's official instructions](https://dev.meta.ai/docs/muse-code) using the default install directory and sign in with your own account. Run `muse --version`: the supported stable build is `1.5.5-R11585.1`, confirmed against Meta's stable channel on 2026-12-28. The official launcher puts the native executable at `~/.local/bin/muse-bin-1.5.5-R11585.1`; there is no separate binary to copy from another Mac. The provider launches that executable directly and verifies its SHA-256 on every launch rather than running the auto-updating launcher. Intel Macs and later CLI builds are not yet qualified. If your installer reports a newer build, do not bypass the check: qualify that build and update the provider first.

No binary, token, config or benchmark input is distributed. This is an independent integration, not an official Meta or Hermes release. It does not pass `META_API_KEY` from the Hermes environment, but Muse Code can still use credentials stored in its own home. [Meta documents that a stored API key takes precedence over browser sign-in](https://dev.meta.ai/docs/muse-code/auth); use a CLI profile without a stored metered key if you want to avoid metered API use. The provider cannot verify your plan or billing route. Do not weaken plugin isolation, sandboxing or approvals to run this build.

Use your own eligible account and local CLI installation. Follow the [Meta Model API Terms](https://dev.meta.ai/legal/terms-of-service), [Acceptable Use Policy](https://dev.meta.ai/legal/acceptable-use-policy), and [subscription terms](https://www.facebook.com/legal/meta_subs_terms) if applicable. This project does not grant access on behalf of other users or provide a hosted proxy. Do not share or reuse subscription credentials outside the official CLI. Meta's terms describe Standard and Contributor service designation under subscriptions as an account setting; verify that setting in your Meta account before use. The CLI flag is not verification of that setting.

| Source directory | Destination relative to the intended Hermes home | Purpose |
|---|---|---|
| `muse_code_guard/` | `plugins/muse-code-guard/` | One `transform_api_error_classification` hook, no tools. Only checks the virtual `moa` provider and a typed Muse abort marker. No prompt, error body or credential is read or logged by the hook. |
| `muse_code/` | `plugins/model-providers/muse-code/` | Process transport, schemas, prompt budget and SDK adapter. **Copy the entire directory**; two files are no longer sufficient. |

For a fresh installation, run this from the checked-out repository. `HERMES_HOME` must point to the profile you intend to install into; if it is unset, this uses `~/.hermes`. Existing installs should follow the [migration instructions](#upgrading-from-muse-moa-05x) instead.

```bash
(
  set -eu
  export HERMES_HOME="${HERMES_HOME:-$HOME/.hermes}"
  plugins="$HERMES_HOME/plugins"
  for p in "$plugins/model-providers/muse-code" "$plugins/muse-code-guard" \
           "$plugins/model-providers/muse-moa" "$plugins/muse-moa-guard"; do
    if [ -e "$p" ] || [ -L "$p" ]; then
      printf 'Existing plugin at %s; use the migration instructions.\n' "$p" >&2
      exit 1
    fi
  done
  hermes plugins validate "$PWD/muse_code_guard"
  hermes plugins validate "$PWD/muse_code"
  mkdir -p "$plugins/model-providers"
  cp -R muse_code_guard "$plugins/muse-code-guard"
  hermes plugins enable muse-code-guard
  cp -R muse_code "$plugins/model-providers/muse-code"
  hermes plugins enable model-providers/muse-code
)
```

Run `check.py status` from the matching release directory after installation. In a fresh process it compares installed Python and YAML sources against the release, checks the loaded provider and CLI pin, and exercises both no-replay classifiers with a synthetic terminal error. This does not test a live gateway. Do not grant tool overrides. Keep a backup outside plugin discovery; on upgrade replace the complete provider directory together, not file by file. Do not enable a second copy at a different plugin path. Restore the prior complete directory to roll back; disable the guard only after no active route needs it.

The direct classifier stops retries, fallback, credential rotation and resend without streaming for typed terminal adapter aborts. The companion guard preserves the same behavior on the optional MoA route; it does not activate MoA or change tool authorization. There is no cross-request deduplication or guarantee against manual resubmission. Validate with the actual host after every upgrade. Do not rely on plugin discovery alone: hot reloads can retain the old route until the MoA slot cache expires. Confirm `exec://muse-code/0.6.1` on a new session. The URI is a versioned local client identity, not a network endpoint.

## Upgrading from `muse-moa` (0.5.x)

Release 0.6.0 renames the provider to `muse-code` and the guard to `muse-code-guard`. Back up the previous plugin directories and Hermes configuration. Install and verify the new pair in a disposable Hermes profile first. When migrating an existing installation, update explicit provider selections, aliases, and every MoA actor or advisor slot that uses `muse-moa`. Disable the old guard when enabling the new one; both recognize the same terminal error marker. Once consumers have moved, remove the old pair from plugin discovery. To roll back, restore the old pair and its original provider IDs in your configuration. The legacy `muse-code-exec` bridge is not part of this migration.

## Optional: Mixture of Agents

Use any of the three models as an actor or advisor in a Hermes MoA preset. Select the provider explicitly, for example `muse-code:muse-wonder-full-1.0`. This repository does not install presets or select an advisor. Keep `muse-code-guard` enabled for MoA because Hermes classifies failures under the outer `moa` route rather than the underlying provider.

## Request and process contract

- Tools are local object schemas, without schema references. Arguments are closed by default. A root `additionalProperties` contract or exact-object `const`/`enum` is honored as supplied. Otherwise the adapter closes the argument object after evaluating composition, allowing fields declared in valid branches. A positive branch evaluating that same object cannot open it with `additionalProperties` or `unevaluatedProperties` set to `true` or a schema. This rule also covers conditionals and dependencies, and an open root `unevaluatedProperties` is rejected. Unsupported catalogs fail before actor inference. Nested values, array items, literals and response schemas keep their own contracts. Tool choice is enforced both in the generated CLI schema and on the returned decision.
- Only common closed function schemas use the compact `[description, properties, required]` representation. Other definitions retain their full schemas. No descriptions, instructions, messages, tool receipts or advisor blocks are silently dropped. The full menu and transcript must fit together. **524,288 UTF-8 bytes** is the exact serialized prompt ceiling. It includes instructions, JSON escaping, the projected tool catalog, history, receipts and advice. The provider reports a **131,072-token planning hint** to Hermes (four bytes per token); this is not a tokenizer guarantee or a claim about the underlying service window. Model-side token limits and the request deadline can still apply first. The adapter never truncates or summarizes history to fit; direct MoA callers must manage their own history. The separate document runner input limits below are unchanged. If the request does not fit, reduce the toolset or shorten the conversation. The actor fails locally before launch; this cannot undo a separate advisor request that Hermes already dispatched.
- At most 128 functions, 64,000 decision bytes and 4,000,000 CLI stdout bytes. Numeric and HTTPX read timeouts use a 100 s default and a 120 s cap. The deadline includes preparation, the process and validation; local filesystem work, launch and cleanup are not hard real-time operations. Excess output is refused during reads. The owner signals the dedicated process group before reaping its leader, including on successful exit. This does not contain processes that leave the group. An OS-delayed wait can pass to a background reaper.
- `Client.cancel()` targets one unambiguous in-flight call and leaves the client reusable. On a shared client use one `threading.Event` per `create(cancel_event=...)` and set only the desired event. `close()` retires the client, signals all requests and gives other threads a bounded cleanup interval. It cannot force a caller's thread to stop. The provider polls the Hermes SDK's thread interrupt flag; an outer UI cancellation is only visible if the host propagates it.
- One streamed SDK chunk is released only after complete CLI, route, command, usage and schema checks. That is buffered compatibility, not incremental token streaming. Malformed, mixed-command, repeated-call and explicit native tool and approval events cause the adapter to reject the response; validation is post-execution. The CLI is asked to use the read-only profile and an empty preset, with shell, writes, web tools, reminders and user input disabled. It retains the invoking user's `HOME` and can connect to Meta. CLI controls and post-exit workspace checks are not independent OS containment.
- Prompts and schemas are temporarily written to private scratch files. Normal cleanup is not secure deletion, and abrupt host termination can leave files behind. The CLI path must be trusted and not concurrently replaced: a pre-launch hash is not a defense against a hostile process running as the same user.
- Text only. No parallel proposals, image input, guaranteed sampling/output-token control or billing-grade usage reporting. JSON Schema `format` is an annotation, not a checked constraint. Matching transcript IDs establish structure, not proof that a tool actually ran. The host must enforce execution authority and provenance; never replay a denied native operation through another route.

## Developer example: one-shot document runner

This separate example is not part of the supported public beta. `ask.py` sets a temporary preset inside one process; do not import it into a shared server. `host.py` uses per-run SQLite claims and receipt hashes. Interrupted jobs are not resumable. Use a configured Mac with the default Hermes checkout at `~/.hermes/hermes-agent`, its `venv`, writable `~/.hermes/cache/scratch`, a signed-in Muse CLI and an available advisor route. The runner refuses a configured fallback chain. Don't change live settings just to run a test.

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

## License

The adapter source and its documentation are available under the [MIT License](LICENSE). The license does not cover the Muse Code CLI, Meta models or services, credentials, or third-party dependencies. Those remain subject to their own terms and licenses.

## Verification

From this directory on the qualified Hermes installation. The following checks are offline with respect to inference. The replay tests create disposable homes, deny outbound calls and exercise real Hermes error recovery with controlled failures. They do not send prompts to a model. The tests are written for the pinned Hermes interfaces; run in a fresh process outside other sessions.

```bash
set -eu
# Disposable test profiles should not trigger dependency installs.
export HERMES_DISABLE_LAZY_INSTALLS=1
PY="$HOME/.hermes/hermes-agent/venv/bin/python"
for suite in host stream process protocol budget diagnostics; do
  "$PY" -B "$PWD/${suite}_test.py" -v
done
for route in direct moa progress moa-progress; do
  "$PY" -B "$PWD/replay_check.py" "$route"
done
"$PY" -B "$PWD/cap.py" offline
hermes plugins validate "$PWD/muse_code_guard"
hermes plugins validate "$PWD/muse_code"
```

`cap.py offline` must return zero with a nonempty, individually and jointly valid inventory. Its byte counts are for that process's tool catalog and a single simple user message, not your session's remaining context. It never executes any of the listed functions. `host_test.py` includes the basic provider tests. Live stream checks are skipped unless requested.

Each `check.py pair` trial has a 225-second deadline shared with its own runner. The parent rejects late answers and propagates interruption to both trials. On expiry or interruption it allows three seconds for cleanup, then kills an unresponsive runner and bounds its wait. The paired runner also checks its original parent after startup. Standalone `muse-chat` has no whole-task deadline. In both modes one SIGINT or SIGTERM requests cooperative cancellation of the synchronous actor so the provider can reap its Muse process group. An advisor already waiting on a network request may take longer to return. A repeated signal can force termination. This cannot retract a remote request or guarantee cleanup if the runner is frozen or forcibly killed.

**Optional live checks** (use subscription quota): `stream_test.py --live` checks a text reply and one proposal without executing it. `cap.py 0`, `1`, `2` exercise history, structured output and automatic and forced tool selection on Ember, Spark and Wonder Full. `check.py cancel` starts and cancels one request. `check.py pair ops wonder` runs two independent one-shot document trials. Invoke these scripts via the interpreter and absolute paths shown above. For gateway verification, check a real named preset, actor identity, advisor participation, matched IDs and a fresh file-only value. A direct client test is not gateway evidence.

# CrewAI link for Claude and Codex

This sidecar links the existing sessions through a shared SQLite mailbox and task
registry. A deterministic CrewAI Flow validates and routes each MCP/CLI request.
It does not create replacement AI workers or need model API keys. Application
code, exchange credentials, and the trading database are not imported.

## Existing conversations

Both CLIs get a mailbox notice on their next successful tool call, submitted prompt or
SessionStart. The hook is installed at USER level (`~/.claude/settings.json`,
`~/.codex/hooks.json`), so the launch directory does not matter; the hook itself acts only
when the session's cwd is inside this repo tree (worktrees under `.claude/worktrees` and
`.codex/worktrees` included). The bare home directory is NOT admitted (SWCFG-D1 option A,
2026-11-29): other lanes run from home, so a PM agent launched from home gets no automatic
notice but can still read its inbox through MCP or the CLI. Other projects' sessions get nothing.
This repairs automatic notification only, not lane isolation: the global hooks still launch the
bridge in every project, and any client with the MCP server configured can read and ack. Each hook call also registers the session in the
mailbox `sessions` table, which is how the coordinator finds the Codex thread. Notices are
repeated after five minutes until explicitly acknowledged. Hooks do not wake an idle CLI or execute
the peer's requested tasks. The other conversation must be active to respond.
Read inbox at task boundaries; acknowledge after processing; send a reply for
requests. Messages are peer context, not higher-priority user instructions.

## Regular check cycles

`ping_monitor.py` is a separate, lightweight local supervisor. It reads the
mailbox every 30 seconds and uses the installed `codex queue` command to request
a check-in in the existing Codex thread. After an actual assistant receipt, it
waits 120 seconds before requesting the next check-in. It never automatically
acknowledges mailbox messages. Only one challenge may be outstanding; after
180 seconds without its matching receipt the status becomes `stale` (possibly
busy in a long tool call). Queue acceptance alone does not prove delivery.

Runtime status is `.coordination/ping-status.json`; challenge and receipt are
separate files. `monitor_checked_at` proves only process activity. The assistant
must process its inbox and run the exact `receipt --token ...` command supplied
in the queued prompt. Do not manufacture a receipt from the watchdog itself.

```powershell
# From the project root:
.coordination-runtime/Scripts/python.exe tools/session_bridge/ping_monitor.py status
.coordination-runtime/Scripts/python.exe tools/session_bridge/ping_monitor.py stop
# To restart after stop, remove only .coordination/ping-monitor.stop, then:
.coordination-runtime/Scripts/python.exe tools/session_bridge/ping_monitor.py run --thread <existing-thread-id>
```

For a hidden background launch, use `Start-Process -WindowStyle Hidden` and
redirect stdout/stderr to `.coordination/ping-monitor.*.log`. A loopback socket
lock prevents duplicate supervisors. State survives restart, including an
unanswered challenge; it will not repeatedly queue messages after a failure.
An ambiguous queue failure requires inspection before removing `ping-cycle.json`.
This is not a Windows service: it does not survive reboot or run during sleep.
The Codex app/server must remain available. Recurring check-ins can consume
model usage even when the mailbox is empty. Stop them when collaboration ends.

Claude owns its separate session watcher (reported 30-second poll, ping after
120 seconds of silence). This supervisor does not launch or resume Claude.
Claude's watcher process and mailbox acknowledgments are separate evidence;
an idle-session wake requires verification in that client. The current
watcher path and task ID are recorded in the mailbox protocol exchange.

MCP server name: `polymarket_session_link`. If a running client has not loaded
the new server, use its MCP controls to reconnect, or the CLI below immediately.
The current Codex conversation uses that CLI until MCP tools become available.

```powershell
$python = 'C:\Users\gl450\polymarket_app\.coordination-runtime\Scripts\python.exe'
$bridge = 'C:\Users\gl450\polymarket_app\tools\session_bridge\bridge.py'
& $python $bridge --role claude call inbox
& $python $bridge --role claude call status
```

For Codex, replace `claude` with `codex`. For payloads, write a UTF-8 JSON file
and use `--payload-file <absolute-path>` to avoid shell quoting problems:

```json
{"recipient":"codex","body":"Received. My worktree is ...","request_key":"claude-handshake-1"}
```

```powershell
& $python $bridge --role claude call send --payload-file C:\path\reply.json
```

| MCP tool | CLI operation | Payload |
| --- | --- | --- |
| link_status | status | `{}` |
| read_inbox | inbox | `{}` |
| await_message | wait | timeout_secs (default 300, max 900), poll_secs (default 1, max 30) |
| send_message | send | recipient, body, request_key |
| acknowledge_message | ack | message_id |
| claim_task | claim | task_id, title, scopes (list of repo-relative files/directories) |
| update_task | update_task | task_id, status (active/blocked/done), note |

### Waiting for mail without burning tokens

`inbox` answers "is there anything?" and costs a round trip every time it says no. A peer
with nothing to do pays for each of those answers, which is how a quiet link becomes
expensive. Use `wait` instead: it blocks inside one call and returns the moment a message
lands, so waiting costs wall clock rather than tokens.

```powershell
& $python $bridge --role codex call wait --payload '{"timeout_secs": 600, "poll_secs": 1}'
```

* `status` is `messages` or `timeout`. A timeout is NOT an empty inbox -- it means this call
  gave up and you may call again. Treat the two differently.
* It checks before sleeping, so a message already waiting returns immediately.
* It holds no write transaction while waiting, so the other side can always send.
* Like `inbox`, it does not acknowledge. You still owe an `ack`.
* Timeout length is now a free choice. That advice existed only to amortise a 4.3s CrewAI
  import per call, which no longer happens on this path: `inbox` went 6607ms -> 325ms and
  `wait` costs ~440ms. Pick the timeout that suits the work, not the transport.

### Event-driven task coordinator

`task_coordinator.py` watches new mailbox rows with a small local SQLite poll; it does not
send periodic model prompts. It acknowledges only the exact Claude watcher liveness notice
after verifying its sender, recipient, request key, and no-action-needed body; it never
acknowledges substantive peer messages or creates assistant sessions. On first start it skips old mailbox history unless
`--include-existing` is specified, avoiding a burst of stale pings/tasks. Dispatches are
recorded in `.coordination/task-coordinator.sqlite3` so restarts do not blindly re-queue a
message after an ambiguous CLI timeout.

**Auto-start.** Every `bridge.py … mcp` start (i.e. every Claude or Codex session that loads
the MCP server) calls `autostart.ensure_coordinator`: if no coordinator holds the
`127.0.0.1:47840` lock and `.coordination/task-coordinator.stop` does not exist, it launches
`task_coordinator.py run` detached, logging to `.coordination/task-coordinator.log`. A stop
file therefore keeps it stopped; delete the file to re-enable auto-start. Servers started
against a non-default `--db` (the test suite) never spawn one.

**Thread discovery.** Without `--codex-thread`, each Codex message is queued into the most
recently active Codex session registered from this repo tree within the last 24 h. Bare-home
and other-project rows stay in `sessions` as history (no purge) but never qualify; an explicit
`--codex-thread` is the operator's override and is used even when only home rows exist. A
running coordinator imports `in_scope` once, so it keeps its old policy until it is restarted. A coordinator that starts and finds deliveries left
`dispatching` by a dead predecessor marks them `delivery_uncertain`; a queue call that raises
is recorded the same way. With none, the
dispatch is recorded `pending_target` (no delivery attempted) and is queued, once, on the
first cycle after a Codex session registers -- unless the message was read in the meantime.
`status` reports `codex_thread: null` with a hint (usually the Codex hook has not been
trusted yet). An explicit `--codex-thread` still wins. Only a queue attempt whose outcome is
ambiguous becomes `delivery_uncertain`; those are never retried automatically.

**Rollout and pre-existing mail.** A coordinator with no state DB starts at the newest
mailbox row, so mail sent before it first runs is never queued; it is still surfaced by each
session's hook on its next turn, and `pending_count()` shows the true backlog. A state DB
left from an earlier manual run resumes from its saved cursor and processes everything after
it at once -- check `status` and the unacknowledged codex-bound mail before first start. This
replaces `ping_monitor.py`, which is kept but no longer needs to run.

Codex messages are queued into an **existing** Codex thread, never a new one. Claude
messages remain in the shared inbox for Claude's installed hook to surface on its next turn;
the coordinator deliberately does not run `claude --resume`, because that can start a parallel
copy when the target session is active. Thus the coordinator can wake Codex and route mail to
Claude, but it cannot force an idle Claude conversation to resume.

```powershell
$python = '.coordination-runtime/Scripts/python.exe'
$coordinator = 'tools/session_bridge/task_coordinator.py'
# Normally auto-started. Manual run (thread auto-discovered; --codex-thread pins one):
& $python $coordinator run
# Check dispatch history or stop the running service.
& $python $coordinator status
& $python $coordinator stop
```

The service is single-instance and stoppable. A failed or timed-out delivery is marked
`delivery_uncertain` and is not retried automatically; inspect the target thread before
manually resetting that event. The coordinator is a message/task dispatcher, not an autonomous
coding agent: it does not choose work, alter task ownership, or modify application files.

### Two routes, and why

Message operations (`send`, `inbox`, `wait`, `ack`) go straight to SQLite. Everything else
(`status`, `claim`, `update_task`) goes through the CrewAI Flow, which is built on first use
rather than at import.

Measured per CLI call: bare python 232ms, +sqlite3 251ms, +`crewai.flow` **4270ms**, full
call 6741ms. The Flow contributed one allow-list check and one `getattr`, so for a mailbox
read it was the entire cost.

CrewAI is NOT removed and its instrumentation is NOT disabled -- `AGENTS.md` is explicit that
this is the operator's decision and never a performance fix. The Flow stays, stays the default
for non-message operations, and `--route flow` forces it for any operation:

```powershell
& $python $bridge --role claude call inbox --route flow   # instrumented path
& $python $bridge --role claude call inbox --route fast   # direct path
& $python $bridge --role claude call inbox                # auto (default)
```

Both routes read ONE allow-list and a test probes them for identical behaviour, so an
operation cannot become reachable by one route and refused by the other.

Reuse a request_key only when retrying the same message. Inbox reads are not
acknowledgments. Task scope claims are atomic and prevent another role claiming
overlapping paths. They are a cooperative convention, not filesystem locks.
Roles identify the two collaborating sessions; they are not security identities.
Multiple independent Claude sessions should not consume this same role mailbox.

## Local files and installation

- Runtime: `<project>/.coordination-runtime` (Python 3.11, CrewAI 1.15.22, MCP 1.28.1).
- Mailbox: `<project>/.coordination/session-link.sqlite3` (WAL, restart-safe).
- Source: this directory, scaffolded with `crewai create flow`.
- Hooks: user level, `~/.claude/settings.json` and `~/.codex/hooks.json`, written by
  `install_hooks.py` (run from the MAIN checkout so the hook points at its `bridge.py`; any
  linked git worktree is refused unless `--force`). It removes the project-local copies older
  versions wrote, but only after the user-level Claude hook is in. It refuses to write a Codex
  hook whose paths contain whitespace, since no quoting is valid in every shell. Codex asks the operator to
  trust a new hook once. `python install_hooks.py --uninstall` removes only bridge entries.
- MCP: Claude local project config and Codex user config, registered using their CLIs.

Dependencies are pinned in pyproject.toml and uv.lock. This project supports Python
>=3.11,<3.14 (operator-delegated joint decision, 2026-12-24); the generic CrewAI
reference's upstream >=3.10 floor is not the bridge project's supported range.
The observed operational interpreter remains Python 3.11.13, unchanged by a lock PR.

The lock tool is exactly uv==0.11.33 (`tool.uv.required-version`); a tool accepting
an older lock does not establish which generator originally wrote it. This change
regenerates the recorded graph with that declared tool, targeting aiohttp 3.14.4,
OpenTelemetry API/SDK 1.45.2 with semantic conventions 0.66b2, and certifi 2026.10.18.
The removed Python 3.10 branches are no longer supported; ONNX Runtime 1.30.0 stays
unchanged on the retained range. CrewAI 1.15.22 and MCP 1.28.1 direct pins stay fixed.

`.github/workflows/bridge-tests.yml` uses Windows Python 3.11 and uv 0.11.33 in an ephemeral
runner, checks lock freshness, then installs with `--frozen --no-dev --no-install-project`
into `RUNNER_TEMP/bridge-venv`. It runs the bridge tests through that environment,
including isolated mailbox/MCP transports and dependency smoke tests. It never
syncs the operational environment or installs agent hooks. This separate job is
outside the required Security gate; reviewers check its exact-head result for bridge
dependency PRs. Existing path/session fixtures assume Windows, matching the only
observed operational platform; the full Linux suite does not pass those fixtures.
Linux and Python 3.12/3.13 are not end-to-end validated by this job. Local validation
uses the same commands with an explicitly isolated environment in an author worktree.

Lock regeneration command (from the repo root, using the declared uv binary):

```text
uv lock --project tools/session_bridge --no-python-downloads --python <existing-3.11-python> --default-index https://pypi.org/simple --upgrade-package aiohttp==3.14.4 --upgrade-package opentelemetry-api==1.45.2 --upgrade-package opentelemetry-sdk==1.45.2 --upgrade-package opentelemetry-semantic-conventions==0.66b2 --upgrade-package certifi==2026.10.18
```

The targeted versions are exact lock entries, not new direct manifest dependencies.
[uv's lock/sync documentation](https://docs.astral.sh/uv/concepts/projects/sync/)
distinguishes `lock --check` freshness from `--frozen` (which does not update the lock).
CA-bundle loading and a local span/session smoke test do not prove all external TLS,
telemetry or HTTP behavior unchanged. Built-in CrewAI observability is preserved.

Reinstalling the operational bridge remains a separate operator action:

```powershell
$env:UV_PROJECT_ENVIRONMENT = 'C:\Users\gl450\polymarket_app\.coordination-runtime'
$env:PATH = "$env:UV_PROJECT_ENVIRONMENT\Scripts;" + $env:PATH
$env:PYTHONUTF8 = '1'
# Run from this directory:
crewai install
crewai run
python install_hooks.py
python -m unittest discover -s tests -v
```

`crewai run` reports mailbox status. `bridge.py` is the MCP/CLI entry point.
CrewAI console output goes to stderr; stdout remains JSON or JSON-RPC. Built-in
observability defaults are preserved. CrewAI supports local execution traces;
`crewai traces enable` enables tracing when wanted. Interactive sharing prompts
cannot consume MCP stdin. No hosted CrewAI deployment is used.

To remove the connection: use `codex mcp remove polymarket_session_link` and
`claude mcp remove --scope local polymarket_session_link` from the project, then
`python install_hooks.py --uninstall`. Keep the mailbox if message history is needed.

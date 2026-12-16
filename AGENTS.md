# Mindledger — Agent Operating Rules

Read this file before running or changing anything in this repository.

## 1. Check Status First
Before starting work or resuming a channel run, inspect current progress across all data folders (read-only) and read `START HERE.md` plus the channel's `<data>/HANDOFF.md`:

```bash
python3 -m mindledger status
```

## 2. Never Overwrite Valid `transcripts/` or `claims/`
- Existing valid `transcripts/<id>.json` and `claims/<id>.json` files are ground-truth work and must never be overwritten or deleted, regardless of which CLI backend or model you use next.
- Never modify or delete anything in finished or paused channel data directories (such as `data/` or `data/absolute_bajoding/`) unless the user explicitly instructs you to.

## 3. Resume With One Command (Multi-CLI & Failover)
Continue paused channel runs via `mindledger resume`, which reads `<data>/state.json`, reuses all valid transcripts and claims, updates `<data>/state.json` + `<data>/HANDOFF.md` atomically after every video and on every exit (`0`, `2`, `3`, `SIGINT`), and automatically runs `tools/recheck.py --data <dir>` on `exit 0`:

```bash
python3 -m mindledger resume --data data/<channel> --backend auto --fallback agy-cli,codex-cli,claude-cli
```

Supported `--backend` choices: `auto`, `agy-cli`, `codex-cli`, `claude-cli`, `custom-cli` (via `--cli-cmd` or `MINDLEDGER_CLI_CMD`), and `anthropic`.
- Do not pass `--bare` to `claude -p` (OAuth session login must remain active).
- When a CLI hits `UsageLimit` (`exit 2`), rate limits, or auth/deprecation errors, automatic failover logs the switch in `<data>/costs.jsonl` and retries on the next backend in `--fallback`.

## 4. Respect YouTube Cooldowns (`exit 3`)
If a run pauses with `exit 3` (YouTube HTTP 403/503 on audio download):
- Stop immediately and wait several hours before rerunning `mindledger resume`.
- Never rotate YouTube clients, pass browser cookies to dodge rate limits, or attempt to bypass YouTube restrictions.

## 5. Git & Proof Rules
- **Never push to GitHub** unless the user explicitly asks you to.
- Keep audio, transcripts, claims, caches, logs, and run outputs out of git.
- Before claiming any code change works, run the full test suite and report exact output:

```bash
python3 -m unittest discover -s tests -t .
```

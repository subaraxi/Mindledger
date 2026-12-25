# Mindledger

**Did they really say it? Check a quote against the video, word for word, with a link to the second.** In your terminal, or inside Claude Code and Codex.

## Quick start: one video, no graphics card, no AI

You need Python 3.10+ and [pipx](https://pipx.pypa.io/stable/installation/).

```bash
pipx install https://github.com/subaraxi/Mindledger/archive/refs/heads/main.zip
```

```bash
mindledger add "https://www.youtube.com/watch?v=Kg05r1xcB9Y"
```

```bash
mindledger check "you have to stop being afraid of making stupid mistakes"
```

```
NOT FOUND word for word
Closest: "So you just like need to stop being afraid of making stupid mistakes."
         https://www.youtube.com/watch?v=Kg05r1xcB9Y&t=168
```

What happens:

```
mindledger add <link> ──> yt-dlp reads the captions ──> ~/Mindledger/my-videos/transcripts/<id>.json
                                                                        │
mindledger check "..." ──────────── searches word for word ─────────────┤
Claude Code / Codex ──> mindledger mcp ──────── the same ───────────────┘
```

`add` prints the exact command that connects your AI app. It takes the captions in the language that is spoken, never YouTube's machine translation, and asks when YouTube does not say which language that is. Captions made by a computer can have wrong words: "found" and "not found" are about the captions, not the sound.

## A whole channel: claims and a mind map

**Turn everything a person has said on video into a ledger of claims, each tied to a quote found word for word, and a mind map to explore it.**

Ask an AI to "summarise this channel" and you get its version of the speaker: things invented, things dropped, nobody can tell which. Mindledger turns that around. The AI only *proposes*. Plain code *decides*:

- **No invented quotes.** Every claim carries an exact quote. `verify.py` keeps it only if the quote is found word for word in the transcript. Proposals that fail are rejected and listed. This checks the quote, not the meaning of the claim line (see Limits).
- **Nothing silently cut.** Every spoken sentence must end up inside a claim or be explicitly marked filler. What is left is counted and shown, not hidden.
- **Everything traceable.** Each claim links to the second the speaker said it.

```
python3 tools/yt-dlp ──> data/raw/<id>.en.vtt ──> transcript.py ──> data/transcripts/<id>.json
                                                                           │
             ┌─────────────────────────────────────────────────────────────┘
             ▼
   claude -p (extract.py)  ──proposes──>  verify.py  ──keeps only exact quotes──>  data/ledger/claims.jsonl
        ▲                                     │                                          │
        └──── unaccounted sentences, pass 2 ──┘                                          ▼
                                                     claude -p (organize.py) ──> data/map/tree.json ──> out/mindmap.html
```

Green = plain code (decides). Purple = AI (proposes). See the picture at the top of `out/mindmap.html`.

## Run it on a channel

This part runs from a downloaded copy of the project (`git clone https://github.com/subaraxi/Mindledger`), not from the quick-start install.

Requirements: Python 3.10+, the [`claude`](https://claude.com/claude-code) CLI (default backend) **or** `pip install anthropic` plus credentials (`--backend anthropic`).

The default source, `--source whisper`, also needs an NVIDIA GPU and Whisper in `.venv/`, made with the same Python you run Mindledger with (≈2.5 GB, plus the 2.9 GB model on first use):

```bash
python3 -m venv .venv
.venv/bin/pip install faster-whisper 'av==14.*' nvidia-cublas-cu12 'nvidia-cudnn-cu12==9.*'
```

No GPU? `--source captions` uses YouTube's subtitles instead (less accurate, see Limits).

```bash
curl -L -o tools/yt-dlp https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp
python3 -m mindledger pilot --channel https://www.youtube.com/@SomeChannel --n 5
xdg-open out/mindmap.html
```

`--all` processes the whole channel. Model answers are cached in `data/cache/`, so a rerun costs nothing and gives the same result; change a prompt and only the affected calls run again. Every call's cost is logged to `data/costs.jsonl`.

One folder per channel: `--data data/<name>` on `pilot`, `ask`, `serve` and `mcp` keeps a second channel apart. Its page is `data/<name>/mindmap.html`; the default `data/` keeps `out/mindmap.html`. The cache `data/cache/` is shared. `python3 tools/recheck.py --data data/<name>` rechecks every quote and map placement with plain code.

## Use it from your AI app

`mindledger mcp` lets Claude Code, Codex and other apps that speak [MCP](https://modelcontextprotocol.io) look things up in the videos you added or a channel you processed. It reads files on your computer, writes nothing and makes no AI call. What a tool returns goes to the AI app that asked, and so to its provider.

```
you type in Claude Code / Codex: "check the quotes in my draft"
        │
        ▼
the AI app ──calls check_quote──> python3 -m mindledger mcp ──searches──> data/<name>/transcripts/<id>.json
        ▲                                     │
        └── FOUND WORD FOR WORD + link, or ───┘
            NOT FOUND + the closest real sentence + link
```

| Tool | You give | You get |
|---|---|---|
| `search` | a question or words | matching quotes from `ledger/claims.jsonl` (for a video without claims: its spoken sentences), each with video, date, time, a link to the second, and the "may be reversed" warning if there is one |
| `check_quote` | a quote | found word for word (whole words; capitals and punctuation ignored) and where, or not found plus the closest real sentence |
| `open_moment` | a video id and a time | the sentences around it, and the link |

Installed with pipx? `mindledger add` prints the command. From a downloaded copy (replace `/path/to/Mindledger` and `<name>`):

```bash
claude mcp add mindledger -s user -e PYTHONPATH=/path/to/Mindledger -- python3 -m mindledger mcp --data /path/to/Mindledger/data/<name>
```

```bash
codex mcp add mindledger --env PYTHONPATH=/path/to/Mindledger -- python3 -m mindledger mcp --data /path/to/Mindledger/data/<name>
```

Several channels: repeat `--data`. All are searched together, every result names its channel, and the AI can pick one with `channel`. Without `--data` it serves `data/` if a channel is there, else what `mindledger add` saved. Use full paths, because the AI app starts the program from its own folder.

"Found" means the words are in the transcript. It does not mean they are true, or that they mean what they seem to mean alone.

```bash
python3 -m unittest discover -s tests -t .
```

## What each file does

| File | Job | AI? |
|---|---|---|
| `mindledger/add.py` | `mindledger add` (captions of single videos into `~/Mindledger/my-videos`) and `mindledger check` | no |
| `mindledger/fetch.py` | Lists the channel, downloads English subtitles + metadata with yt-dlp (with pauses to avoid HTTP 429) | no |
| `mindledger/asr.py` | Default source: downloads each video's audio (`yt-dlp -f bestaudio`, one at a time) and transcribes it with Whisper large-v3 on the GPU (worker in `.venv/`) | no (speech recognition) |
| `mindledger/transcript.py` | Parses YouTube's rolling captions so each line is kept once, with a time per word; splits into numbered sentences | no |
| `mindledger/extract.py` | Sends ~50-sentence chunks to the model; asks for one-idea claims, exact quotes, and filler labels; re-asks for missed sentences | proposes |
| `mindledger/verify.py` | Exact-quote check, sentence spans, coverage numbers, "check wording" flag | **decides** |
| `mindledger/meaning.py` | "May be reversed" warning: a "not" in the claim or in the quote, but not in both. List them: `python3 tools/check_meaning.py --data data/<name>` | no, warns only |
| `mindledger/organize.py` | Model names themes / subthemes / same-idea groups; code checks every claim is placed exactly once | proposes, code checks |
| `mindledger/render.py` | One offline HTML page: search, collapsible map, audit table | no |
| `mindledger/ask.py` | `python3 -m mindledger ask "question"`: AI picks map groups and extra words; code builds candidates (groups + BM25); AI picks quotes and writes a cited summary; code keeps only candidates whose quote is found again in the transcript, and summary lines whose every cited id survived. "Not found" comes with a word count over all spoken sentences | proposes, code **decides** |
| `mindledger/serve.py` + `ask_page.html` | `python3 -m mindledger serve`: the same ask, as a page at http://127.0.0.1:8765 (this computer only). Shows how it works, the cited summary, each quote with a link to that second, what the check removed, and earlier questions (free to reopen) | no (runs `ask.py`) |
| `mindledger/mcp.py` | `python3 -m mindledger mcp`: the three tools above for AI apps, over stdin/stdout. Standard library only; answers MCP 2026-07-28 and the older versions that open with `initialize` | no |
| `mindledger/llm.py` | `claude -p --json-schema` or Anthropic SDK structured outputs; disk cache; cost log | — |

## Why it is built this way

| Choice | Evidence |
|---|---|
| Never summarise the whole corpus in one go | Maynez et al., *On Faithfulness and Factuality in Abstractive Summarization*, ACL 2020: hallucinations in over 70% of single-sentence summaries (2020-era models). |
| Small chunks, never the whole channel at once | Liu et al., *Lost in the Middle*, TACL 2024: models use information at the start and end of long inputs best and miss the middle. |
| Atomic claims checked against the source | Min et al., *FActScore*, EMNLP 2023; Metropolitansky & Larson, *Claimify*, ACL 2025 (claim extraction measured by coverage). |
| A graph of grouped ideas, not a flat list | Edge et al., *From Local to Global: A GraphRAG Approach*, 2024: graph indexes help corpus-wide "what are the themes" questions. |
| Let the reader build on the map | Schroeder, Nesbit, Anguiano & Adesope, *Educational Psychology Review* 2018: constructing concept maps (g = 0.72) beats studying given ones (g = 0.43). |

## Limits, stated plainly

- Quotes are checked against the Whisper transcript, not against the audio itself. Whisper can mishear too ("Riga in the desert", unconfirmed). YouTube's `en` caption track can be reworded; use `--source captions` only knowing that.
- The one-line `claim`, the branch names and the `ask` summary are the AI's words. The quote is the speaker's. No code checks that they mean the same: "I do not think X" contains the words "think X". Read the quote.
- `meaning.py` warns "may be reversed" when a "not" is on one side only and the words just before the quote do not explain it. Most warnings are still false alarms. Measured 25 Dec 2026 on 19,545 claims: 41 warnings; judged by Codex with the speech around them, 31 were fine, 4 unclear and 6 reversed (on a second reading, 4 of those 6 looked fine and 2 need someone to listen). As a test, it caught 80% of 3,479 dropped "not"s and 61% of added ones that were planted, on the same claims it was tuned on. English only; it misses sarcasm, opposites such as good/bad, and other people's opinions.
- The quote check keeps the letters of every language. Tests cover English, Arabic, Russian, French, Hindi, Chinese and Japanese text; no full non-English channel has been run yet. `--source captions` fetches English subtitles only. Thai, Lao, Khmer and Burmese are written without spaces and are not split into words, so short quotes in them can be rejected.
- `mindledger mcp`: `search` is a word search, not a search by meaning, and where a video has claims it searches those, not every spoken sentence (`check_quote` searches every sentence). Words match when they start with the same 5 letters. The closest sentence is the closest in wording, not in meaning. Times are when the sentence starts.
- Claims whose wording drifts from their quote are flagged "check wording".
- "Filler" labels come from the model; they are listed per video in `data/claims/<id>.json` for review.
- Subtitles and full transcripts are the creator's work; they stay out of git (`.gitignore`).

## License

MITNC-1.0 (MIT + No Claude), see [LICENSE](LICENSE). This covers the code only. Transcripts, claims and other output made from a channel are the creator's words and are not part of this repository.

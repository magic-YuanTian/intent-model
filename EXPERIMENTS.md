# Complete evaluation: setup and how to run each baseline

Every system is scored on complete test sets, with the same questions and the same metric: F1 on the ambiguous class,
precision, recall, and the share of clear questions flagged.

| Set | Questions (ambiguous) | Source of the question list | Database context shown to an LLM |
|---|---|---|---|
| `amb440` | 440 (131) | AMBROSIA re-split used by IntentRL and AIR (`data/baselines_ext/resplit/resplit.bin`) | the authors' dump: CREATE statements and all rows |
| `amb3819` | 3,819 (1,149) | AMBROSIA test split (`data/ambrosia_dl/extracted/data/ambrosia.csv`) | AMBROSIA's dump: CREATE statements and all rows |
| `ambiqt-heldout` | 1,534 (224) | `eval_sets/ambiqt-heldout.json` (in this repository) | zero-shot: schema with three sample values per column; AIR and IntentRL: CREATE statements |
| `ambiqt-tables` | 2,024 (886) | `eval_sets/ambiqt-tables.json` (in this repository) | same |

Rules that hold for every LLM run:

- No prompt contains a database name. AMBROSIA and AmbiQT names reveal the ambiguous word or column
  (`amb__vague_2cols_cost`, `battle_death__battle__id`). Earlier sampled LLM runs on AmbiQT and on AMBROSIA word questions
  showed the name and are superseded by these runs.
- AMBROSIA: a question and its clear rewrites never share a context. The k-th question of a database goes to context k.
- The question list and its order are fixed by `full_llm.items(<set>)`.

## Systems

| System | Script | Where it runs |
|---|---|---|
| Ours | stored features, `full_llm.ours` | this server (`.cache/detfeats_*`, `.cache/ext440_ours_*`) |
| Zero-shot Claude Opus 5.5 / Sonnet 5.5 | `full_llm.py` | this server, Claude Code subagents (no API) |
| IntentRL-4B | `full_intentrl.py` (vLLM) and `ext_intentrl.py` (440) | this server, one GPU |
| AIR with Claude Opus 5.5 / Sonnet 5.5 / Haiku 5.5 | `air_api.py` | another machine with an Anthropic API key |

`python full_llm.py report` prints one block per set with every system that has answers and writes `.cache/full_results.json`.

## AIR on another machine

AIR is re-implemented from the paper (arXiv 2610.24248; no code was released): Anchor, then up to four Adversary rounds
(skipped when the Anchor's confidence is at least 0.95, an alternative below 0.5 is dropped, at most five interpretations),
then one SQL query per interpretation (up to three attempts on an execution error). A question is flagged when its
queries give at least two different results on the database. Prompts are the paper's Appendix A (`ext_llm.py`).

### 1. Code and packages

    git clone https://github.com/magic-YuanTian/intent-model && cd intent-model
    pip install -r requirements.txt pyyaml

### 2. Data (not in the repository)

AMBROSIA must not be re-uploaded, so the data is copied machine to machine. From this server copy, keeping the paths:

| Path | Size | Needed for |
|---|---|---|
| `data/ambrosia_dl/` | 71 MB | `amb3819` questions and dumps, AIR few-shot examples |
| `data/ambrosia_dbs/` | 31 MB | executing SQL on AMBROSIA databases |
| `data/baselines_ext/resplit/resplit.bin` | | `amb440` questions and dumps |
| `data/ambiqt_dbs/` | 405 MB | executing SQL on AmbiQT databases |

For example `rsync -a server:/home/yuan/research/intent/data/{ambrosia_dl,ambrosia_dbs,ambiqt_dbs} data/` and the same for
`data/baselines_ext/resplit/`. The Spider directory is not needed for these sets.

Check:

    python -c "import full_llm as F; print({s: len(F.items(s)) for s in F.SETS})"
    # {'amb440': 440, 'amb3819': 3819, 'ambiqt-heldout': 1534, 'ambiqt-tables': 2024}

### 3. Run

    export ANTHROPIC_API_KEY=...
    python air_api.py opus amb440 8          # model, set, parallel requests
    python air_api.py opus ambiqt-heldout 8
    python air_api.py opus ambiqt-tables 8
    python air_api.py opus amb3819 8
    # then sonnet and haiku the same way

Each run is resumable: answers are stored under `.cache/llm_jobs/ext_air_<label>_<stage>/`, and a rerun continues from the
first missing answer. The result is `.cache/full_flags_air_<model>_<set>.json` (question id to flag).

Cost measured on 100 questions of `amb440`: about 17,500 tokens per question with Claude Opus 5.5, 13,100 with Sonnet 5.5,
13,900 with Haiku 5.5. Expect about 7.7M tokens for `amb440` and about 135M for all four sets with one model.
Suggested order: `amb440` first (the set of the published comparison), then the two AmbiQT sets, then `amb3819`.

### 4. Bring the results back

Copy `.cache/full_flags_air_*.json` to `.cache/` on this server and run `python full_llm.py report`. The AIR rows appear
next to the other systems on the same questions.

### 5. Fidelity of the AIR re-implementation (read before running)

Known differences from the paper: (1) `ext_llm.PER_JOB = 10` puts ten questions in one prompt, the paper makes one call per
question; for an API run set `PER_JOB = 1` (the few-shot examples are then repeated in every call, so use prompt caching);
(2) the paper's five few-shot examples are not published, ours are five AMBROSIA few-shot questions from databases outside
the test split; (3) the 100-question pilot was answered by Claude Code subagents, not by plain API calls; (4) one Sonnet
Adversary round (13 questions) was stopped by the provider and counted as "no new interpretation".
Check first: run Claude Opus 5.5 on `amb440` (the setting the paper reports) and compare with the paper's numbers before
running the other sets.

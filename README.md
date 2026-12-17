# intent-model

Ambiguity detection for text-to-SQL. For each database an intent space is built once, offline: a list of exclusive
groups, each one a decision a question can leave open, with its readings. Online, one encoder reads a question against
every group and reports the groups the question leaves open. No LLM is used at query time.

## Quick start

    pip install -r requirements.txt
    python cli.py download                             # trained model, 1.7 GB, from huggingface.co/DoctorChaos/intent-model
    python cli.py add path/to/shop.sqlite              # register any SQLite database as "shop"
    python cli.py build shop                           # once per database (ANTHROPIC_API_KEY for the word groups)
    python cli.py ask shop "Which stores sell each product?"

Try it without an API key on the small example database:

    python cli.py add examples/gym.sqlite
    python cli.py build gym --llm none
    python cli.py ask gym "What classes does each gym offer?" "List the name and city of every gym."

`python cli.py build shop --llm none` builds only the rule groups: no LLM and no API key. Rule groups cover ambiguity that
comes from sentence structure and schema structure; word groups (one everyday word fits several columns or tables) need
the LLM step.

Output of `ask`, one object per question:

    {"question": "What classes does each gym offer?", "ambiguous": true, "score": 1.0,
     "groups": [{"kind": "O", "name": "every class or gym, through gym_class",
                 "readings": ["each one separately with its own: ...", "only what all of them have in common: ..."],
                 "score": 1.0}]}

A question is ambiguous when some group scores 0.5 or more. `kind` is E (which element), O (how elements combine) or
X (where a threshold is); see `TAXONOMY.md`.

## As a service

    python cli.py serve --port 8000
    curl -s localhost:8000/detect -d '{"db": "shop", "question": "Which stores sell each product?"}'

or with Docker (databases and model are mounted from `data/` and `.cache/`):

    docker build -t intent .
    docker run -p 8000:8000 -v $PWD/data:/app/data -v $PWD/.cache:/app/.cache intent

A GPU is used when present. On CPU a question takes a few seconds with the large encoder.

## What is where

| Path | Content |
|---|---|
| `cli.py` | the entry point above |
| `detector.py`, `joint.py` | online: the reading model and the fixed decision rule |
| `triggers.py`, `cross.py` | offline: rule groups from schema and data |
| `groups.py`, `verify3.py`, `build_db.py` | offline: word groups proposed and rated by an LLM |
| `RECIPE.md` | every experiment, with commands and numbers |
| `train_data/`, `annotations/` | training data and offline annotations (no AMBROSIA content) |
| `release/` | model card and upload script |
| `slides/` | slide sources |

## Training

    JOINT_TAG=EU JOINT_MODEL=microsoft/deberta-v3-large TAB_FROM=1 QSUFFIX=0.3 \
    READ_EXTRA=.cache/trigpairs_aw.json READ_EXTRA_X=1 JOINT_LR=1e-5 JOINT_BS_ROLE=24 JOINT_BS_READ=16 python joint.py train 10

About 3 hours on one 24 GB GPU. The checkpoint also holds a role layer from an auxiliary training task; the detector does not use it (`RECIPE.md`, 2026-12-17). Needs the Spider data set (`INTENT_SPIDER=<path>`) and the files in `train_data/`.

## Results and limits

F1 on the ambiguous class, fixed rule, one training run: AMBROSIA test (3,819 questions) 80.3; AmbiQT tables 88.3,
AmbiQT synonymous columns 69.8; pooled over 7,509 questions 81.8. The detector is strong where the ambiguity is in the sentence structure (about 90 F1) and
weaker where one word fits several columns or tables, where a zero-shot prompt with a large LLM does better. Details in
`RECIPE.md`.

---
license: cc-by-sa-4.0
language: en
base_model: microsoft/deberta-v3-large
tags: [text-to-sql, ambiguity-detection]
---

# Reading model for ambiguity detection in text-to-SQL

Code: https://github.com/magic-YuanTian/intent-model

For each database an intent space is built once, offline: a list of exclusive groups, each one a decision a question can
leave open, with its readings. One encoder reads a question against every group and returns P(not involved), P(stated),
P(left open). A question is flagged as ambiguous when a group is left open with a score of 0.5 or more. No LLM is used at
query time.

| File | Encoder | Parameters | Use with |
|---|---|---|---|
| `joint_RL10.pt` | microsoft/deberta-v3-large | 435M | `JOINT_TAG=RL JOINT_MODEL=microsoft/deberta-v3-large` (default of `cli.py`) |
| `joint_RB10.pt` | microsoft/deberta-v3-base | 184M | `JOINT_TAG=RB JOINT_MODEL=microsoft/deberta-v3-base` |

Both are trained with the same data and recipe (see `RECIPE.md` in the code repository).

    git clone https://github.com/magic-YuanTian/intent-model && cd intent-model
    pip install -r requirements.txt
    python cli.py download --repo DoctorChaos/intent-model
    python cli.py add examples/gym.sqlite
    python cli.py build gym --llm none
    python cli.py ask gym "What classes does each gym offer?"

## Results (F1 on the ambiguous class, every question of each set, one training run)

| Model | AMBROSIA test (3,819) | AmbiQT columns (1,534) | AmbiQT tables (2,024) | BIRD written (132) | Pooled (7,509) |
|---|---|---|---|---|---|
| DeBERTa-v3-large | 79.7 | 65.9 | 87.5 | 69.9 | 80.9 |
| DeBERTa-v3-base | 80.3 | 63.6 | 85.2 | 73.0 | 80.0 |

Compute per question: about 1.5 TFLOPs (large) and 0.4 TFLOPs (base).

## Limits

Strong where the ambiguity is in how a question combines things (each or all, which items a filter covers: about 90 F1).
Weaker where one word or a synonym can mean several columns or tables (64 to 88 F1), where a zero-shot prompt with a large
LLM does better. No AMBROSIA test database or question is used in training.

## Training data and license

Spider (CC BY-SA 4.0), the AmbiQT train split (built from Spider), and questions written by an LLM for groups of the
Spider-train databases. The weights are released under CC BY-SA 4.0 to match the training data.

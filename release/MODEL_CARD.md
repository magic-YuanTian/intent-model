---
license: mit
language: en
base_model: microsoft/deberta-v3-large
tags: [text-to-sql, ambiguity-detection]
---

# Reading model for ambiguity detection in text-to-SQL

One encoder with two heads. Given a question and one exclusive group of a database (a set of mutually exclusive readings,
built offline), the read head returns P(not involved), P(stated), P(left open). A question is flagged as ambiguous when a
group is left open with a score of 0.5 or more. No LLM is used at query time.

| File | Encoder | Parameters | Training |
|---|---|---|---|
| `joint_EU10.pt` | microsoft/deberta-v3-large | 435M | final recipe, corrected labels of table groups |
| `joint_EL10.pt` | microsoft/deberta-v3-large | 435M | final recipe before the label correction |
| `joint_AX10.pt` | microsoft/deberta-v3-base | 184M | same data, base encoder |

The files are PyTorch state dicts of `joint.Net` in the code repository. Put a file in `.cache/` and select it with
`JOINT_TAG=EU JOINT_MODEL=microsoft/deberta-v3-large` (tag = file name without `joint_` and `10.pt`).

    from detector import Detector, score, findings
    d = Detector("<database name>")            # needs the offline groups of this database in .cache/
    f = d.features(["When were the computers purchased?"])[0]
    print(score(f), findings(f))               # question score, open groups with their readings

## Results (F1 on the ambiguous class, fixed rule at 0.5, one training run)

| Test set | Questions | `joint_EU10` | `joint_EL10` |
|---|---|---|---|
| AMBROSIA test, re-split used in the literature | 440 | 80.4 | 82.8 |
| AMBROSIA test, original wording | 3,819 | 80.9 | 79.8 |
| AmbiQT held-out, synonymous columns | 1,534 | 70.0 | 67.3 |
| AmbiQT tables | 2,024 | 87.7 | 84.4 |
| BIRD, written questions on 11 unseen databases | 132 | 52 of 88 found, 7 of 44 clear flagged | 51 of 88, 6 of 44 |

## Limits

Strong on ambiguity that comes from sentence structure (each or shared, what a condition covers: about 90 F1). Weaker
where one word fits several columns or tables (65 to 70 F1 on AMBROSIA), where a zero-shot prompt with a large LLM is
better. Trained on Spider-train databases; no AMBROSIA test database or question is used in training.

## Training data

Spider (CC BY-SA 4.0), the AmbiQT train split, and questions written by an LLM for groups of the Spider-train databases.
See `train_data/README.md` and `RECIPE.md` in the code repository.

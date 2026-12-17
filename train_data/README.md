# Training data

Everything the reading model is trained on. No AMBROSIA content: the AMBROSIA authors ask that the data set is not
re-uploaded, so nothing derived from its databases or questions is in this repository.

| File | Rows | What |
|---|---|---|
| `group_read_pairs_seed{10,11,12}.json` | 34,894 each | (question, word group text, label) with label 0 not involved, 1 stated, 2 left open; frozen snapshots |
| `trigger_pairs_balanced*.json` | 67k | the same for rule groups, earlier recipes |
| `inputs/trigpairs_aw.json` | 68,145 | rule-group rows of the current recipe (`READ_EXTRA`) |
| `inputs/ambiqt_train_rows.json` | 18,291 | AmbiQT train split: Spider-train question, the doubled column or table, its two synonyms |
| `inputs/real_group_labels.pkl` | 102,287 | real Spider-train questions labelled against each group from their reference SQL |
| `inputs/real_rewrites_strong.pkl` | 1,488 usable | LLM rewrites that leave a group open (written by GPT-5.4, cannot be regenerated) |
| `group_rel_pairs_seed0.json` | | pairs for the earlier group-relation model |

`xenc_train.pkl` (91 MB, pairs of the role head) is rebuilt by `xenc.training_pairs()` and is not in the repository. The role task is an auxiliary training task only: its output is not used online since 2026-12-17 (`RECIPE.md`).
Sources: Spider (CC BY-SA 4.0) and AmbiQT, which is built from Spider. Questions written by an LLM are marked as such in `RECIPE.md`.

Current recipe (final encoder, corrected labels of table groups):

    JOINT_TAG=EU JOINT_MODEL=microsoft/deberta-v3-large TAB_FROM=1 QSUFFIX=0.3 \
    READ_EXTRA=.cache/trigpairs_aw.json READ_EXTRA_X=1 JOINT_LR=1e-5 JOINT_BS_ROLE=24 JOINT_BS_READ=16 python joint.py train 10

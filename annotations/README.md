# Offline annotations

`word_groups/`: the word groups of every database except the AMBROSIA ones (Spider, the AmbiQT variants, 11 BIRD dev
databases), as produced by the offline pipeline (`groups.py`, `verify3.py`). One JSON file per database and step:

- `groups_raw_<db>.json`, `groups_<db>.json`: proposed and completed groups
- `groups_siblings_<db>.json`: look-alike groups added by rule
- `groups_verify_<db>.json`, `groups_verify3_<db>.json`: strength judgements (duplicates / alternatives / parts / different)
- `phrases_more_<db>.json`: extra everyday words per group

These files were written by GPT-5.4 on 2026-11-24. The pipeline reads them from `.cache/` under the same names.
The groups of the AMBROSIA databases are not included (the authors ask that the data set is not re-uploaded); rebuild them
with `rebuild_model.py`.

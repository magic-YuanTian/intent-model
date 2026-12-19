# Training recipe

> **Current pipeline (2026-11-28): ONE online model**, `checkpoints/joint_G10.pt` (before: `joint_F10.pt`). Sections 1-3 further
> down describe the three earlier separate models; they are kept because the one model reuses their
> training data unchanged (the group-relevance model of section 2 is no longer used at all).

## 0. The one model (`joint.py`)

- Base: public `microsoft/deberta-v3-base` (184M parameters), one encoder with two linear heads:
  - **role head** (10 logits): (question, schema item text) -> roles asked of the item;
  - **read head** (3 classes): (question, group or trigger text) -> none / named / open.
- Command (one 24 GB GPU, about 70 minutes, 22.6k steps):
  `JOINT_TAG=F READ_EXTRA=.cache/trigpairs_bal.json READ_EXTRA_X=1 python joint.py train 10`
- Settings: AdamW lr 2e-5, weight decay 0.01, one-cycle schedule with 6% warm-up, bf16 autocast.
  Role batches of 48 (one pass over the role pairs), read batches of 32 (four passes over the read
  pairs); the two kinds of batches are interleaved at random. Seed 10 sets data sampling and init.
- Role-head data: `train_data/xenc_train.pkl` (711,987 pairs; section 1).
- Read-head data = element-group pairs + trigger pairs:
  - element groups: `group_read.data(seed)` (section 3; snapshot `train_data/group_read_pairs_seed10.json`);
  - triggers: `train_data/trigger_pairs_balanced.json` (31,967 pairs), built as follows.
    1. `triggers.py` lists the structural triggers of a database (no LLM).
    2. `trigger_data.py export <tag> <db...>`: per database a sample of triggers; an offline annotator
       (subagent, see `.claude/skills/offline-llm`) writes for each one open question, two questions that
       each select one reading, and four plain questions. Tags used, all on Spider-train databases:
       `train` (24 DBs, Sonnet), `train2` (64 DBs, Sonnet), `m2m` (60 DBs, many-to-many and join paths,
       Sonnet), `scope` (85 DBs, quantifier-scope triggers, Opus). The sampled triggers of each tag are
       frozen in `.cache/trigdata_<tag>_places.json`, the answers in `.cache/trigdata_<tag>.json`.
    3. `trigger_pairs.py <tag...>`: question x own trigger (open = 2, named = 1), and "none" pairs with
       other triggers of the same database.
    4. `trigger_real.py 40 4`: real Spider-train questions x triggers, never open: named if the SQL
       touches the trigger, else none; for relation triggers a question using all tables is left out.
    5. `trigger_mix.py bal train train2 m2m scope`: generated pairs twice, plus at most one real pair
       per generated pair of the same trigger type.
- Evaluation: `JOINT_TAG=F python eval_kinds.py` and `JOINT_TAG=F python eval_scope_test.py`.

### Reference results of `joint_F10.pt` (single model, accuracy / F1)

| Kind | Data | Result |
|---|---|---|
| E, element groups | AmbiQT dev | 78.9 / 60.7 |
| | AMBROSIA vague, few-shot split | 91.4 / 81.6 |
| | AmbiQT held-out | 88.4 / 66.4 |
| | AmbiQT tables | 89.2 / 88.0 |
| | AMBROSIA vague test, our dev half / our test half | 84.4 / 70.0 and 84.0 / 68.1 |
| O, quantifier scope | AMBROSIA scope, few-shot split (used in development) | 81.0 / 64.2 |
| | AMBROSIA scope, test (1,350 questions, run once) | 80.3 / 61.2 (P 89, R 47) |
| O, attachment | AMBROSIA attachment, few-shot split (used in development) | 85.2 / 77.1 |
| | AMBROSIA attachment, test (978 questions, run once) | 85.4 / 76.4 (P 83, R 71) |
| all kinds | our 12 generated test databases, 339 questions | 83.8 / 74.2 |

### Reference results of `joint_G10.pt` (current model; trained on `trigpairs_bal5.json`, accuracy / F1)

| Kind | Data | joint_F10 | joint_G10 |
|---|---|---|---|
| E, element groups | AmbiQT dev | 78.9 / 60.7 | 80.8 / 58.5 |
| | AMBROSIA vague, few-shot split | 91.4 / 81.6 | 90.1 / 79.5 |
| | AmbiQT held-out | 88.4 / 66.4 | 88.5 / 64.2 |
| | AmbiQT tables | 89.2 / 88.0 | 88.4 / 86.4 |
| | AMBROSIA vague test, our dev half / our test half | 84.4 / 70.0 and 84.0 / 68.1 | 83.8 / 69.1 and 83.7 / 67.5 |
| O, quantifier scope | AMBROSIA scope, few-shot split | 81.0 / 64.2 | 85.0 / 71.6 |
| | AMBROSIA scope, test (1,350 questions) | 80.3 / 61.2 | 80.2 / 60.7 (P 90, R 46) |
| O, attachment | AMBROSIA attachment, few-shot split | 85.2 / 77.1 | 88.0 / 82.7 |
| | AMBROSIA attachment, test (978 questions) | 85.4 / 76.4 | 90.1 / 85.1 (P 85, R 85) |
| all kinds | generated test 1, 339 questions (with cue rule) | 87.3 / 78.2 | 88.8 / 81.2 |
| all kinds | generated test 2, 821 questions (with cue rule) | 90.5 / 82.8 | 91.2 / 84.9 |
| all kinds | independent set, 120 ambiguous + 60 clear (new triggers) | detected 62% | detected 73%, 85% given a site, false alarms 8% |

The AMBROSIA scope / attachment test sets were evaluated a second time with G10 (first time with F10);
G10 was adopted because of the new trigger types, not because of these numbers. E results are 1-2 F1
lower than F10 on every E set, which is inside the seed spread seen before but all in one direction.
Sonnet baseline on the same questions: generated test 1 87.0 / 74.4, test 2 87.1 / 71.8; recall on open
questions of test 2, Sonnet / G10: E 80 / 78, O 37 / 90, X 100 / 96.

Not yet verified: a second seed of the joint model (single models of the earlier reading model varied
by about 3 F1 between seeds), and a retraining from the `train_data/` snapshots alone.

---

# Earlier separate models (data sources reused by the one model)

Everything the online pipeline needs is three small models, all fine-tuned from the public
`microsoft/deberta-v3-base` (184M parameters). No model or API beyond these is used at query time.
This file is the recipe to retrain them from the public base model; our own checkpoints are kept in
`checkpoints/` with checksums in case the weights cannot be released.

Environment used: Python 3.11, torch 2.6.0+cu124, transformers 4.57.1, numpy 2.2.6, one 24 GB GPU,
bf16 autocast. Run from the project root with `PYTHONUTF8=1`.

## Models

| Model | File | Input -> output | Used for |
|---|---|---|---|
| Cross-encoder | `xenc.py` | (question, schema item text) -> logits for 10 roles (select, filter, group, order, extreme, agg:count, agg:sum, agg:avg, table, count) | which members of a group the question uses (relevance, entropy) |
| Group relevance | `group_rel.py` | (question, group text) -> 1 logit | is the question about this group |
| Reading model | `group_read.py` | (question, group text) -> 3 classes: none / named / open | does the question leave the group open |

## 1. Cross-encoder (`checkpoints/xenc.pt`)

- Command: `python xenc.py train`
- Hyperparameters: 1 epoch, batch 48, AdamW lr 2e-5, weight decay 0.01, max length 160.
- Training set: `train_data/xenc_train.pkl` (built by `xenc.training_pairs(n_cat_per_db=1500, n_neg=10, seed=0)`).
  Each row is (question, item text, target per role, valid-role mask).
  - Real Spider-train questions of the databases NOT in `splits.json["train"]`, each counted three
    times, labelled from the gold SQL (`gold_atoms`).
  - Up to 1,500 LLM-written catalogue questions per database in `splits.json["train"]`
    (`styled.full`, files `.cache/catalogue*_{db}.json`), labelled from their SQL.
  - Per question: all positive items, up to 10 negatives (two thirds from the same tables), and the
    whole-result item.
- No evaluation database (Spider dev, AmbiQT, AMBROSIA) is in the training set.

## 2. Group relevance (`checkpoints/group_rel.pt`)

- Command: `python group_rel.py train`
- Hyperparameters: 3 epochs, batch 32, AdamW lr 2e-5, weight decay 0.01, one-cycle schedule with
  10% linear warm-up, seed 0, max length 128.
- Training set: `group_rel.training_pairs(seed=0, n_neg=16, n_far=4, n_mix=10)` over the Spider-train
  databases (`either_both.group("spider")`). Rows are (question, group text, 0/1).
  - Positives: the LLM-written example questions of the group (either / only / both), and real or
    catalogue questions whose SQL touches a member.
  - Negatives: example questions of other groups (far = no shared table, near = shared table, no
    shared member), and real or catalogue questions whose SQL touches no member; equal numbers of
    positives and negatives from each source.
  - Mixed questions: an example joined with an unrelated question is positive; two unrelated
    questions joined are negative.
- Snapshot: `train_data/group_rel_pairs_seed0.json` (129,168 pairs, 64,609 positive).
  Caveat: this snapshot was exported on 2026-11-27 from the cached example files; the checkpoint was
  trained on 2026-11-24, before sibling groups were added to the group space, so the snapshot can
  differ slightly from the data the checkpoint saw. Retraining from the snapshot is the reference
  from now on; rerun the evaluation after retraining.

## 3. Reading model (`checkpoints/group_read_{10,11,12}.pt`, the three are averaged)

- Command: `python group_read.py train 10` (and 11, 12); then `python group_read.py score 10` etc.
- Hyperparameters: 4 epochs, batch 32, AdamW lr 2e-5, weight decay 0.01, one-cycle schedule with
  10% linear warm-up; the seed sets both the data sampling and the initialisation.
- Group text: `"{kind}: {members, shuffled} ; words: {phrases}"`, the phrase list dropped half of the
  time (`gtext`).
- Training set (`group_read.data(seed)`), Spider-train databases only; snapshots
  `train_data/group_read_pairs_seed{10,11,12}.json` (34,894 rows each: none 18,180, named 5,952,
  open 10,762):
  - named / none: real Spider-train questions with each group of their database, labelled from the
    gold SQL (`real_collect.py` -> `.cache/real_group_labels.pkl`).
  - open: minimal rewrites of real questions that replace the named member by the group's broad word
    (`real_rewrite.py` -> `.cache/real_rewrites_strong.pkl`, 1,488 usable; written by GPT-5.4 on a
    gateway that no longer exists, so this file is the source of truth and must be shipped). The
    original question of each rewrite is a `named` row; the rewrite shown with an unrelated group of
    the same database is a `none` row.
  - duplicate-type groups: AmbiQT TRAIN split (`.cache/ambiqt_train_rows.json`, at most 6 questions
    per doubled column or table): the question is `open` for the group of the two synonyms; a real
    question that does not use that column or table is `none`.

## Data that cannot be regenerated

These were written by an LLM service we no longer have. They are inputs to the recipe and are kept
as files; regenerating them with another LLM gives a different but equivalent training set.

- `.cache/catalogue*_{db}.json` (catalogue questions with SQL), `.cache/eitherboth2_{db}.json`
  (example questions per group), `.cache/real_rewrites_strong.pkl` (rewrites).
- The frozen training sets in `train_data/` remove this dependency for retraining the three models.

## Checkpoints

`checkpoints/SHA256SUMS` lists the five files (`xenc.pt`, `group_rel.pt`, `group_read_10.pt`,
`group_read_11.pt`, `group_read_12.pt`). They are hard links to `.cache/`; the pipeline loads from
`.cache/`.

## Reference results of these checkpoints (`python unified.py`, accuracy / F1)

AmbiQT dev 84.3 / 65.7; AMBROSIA dev 90.1 / 78.4; AmbiQT held-out 89.7 / 67.6; AmbiQT tables
90.9 / 89.7; AMBROSIA test 85.0 / 67.0 (our development half 85.7 / 69.7, our test half 84.2 / 64.0).

## Not yet verified

- A retraining from `train_data/` has not been run end to end; the three single-seed reading models
  differ by about 2.5 F1 on the AMBROSIA development half, so expect that much variation.
- The training scripts rebuild their data from the cache files; a loader that trains directly from
  the `train_data/` snapshots (checksums in `train_data/SHA256SUMS`) still has to be added.

## LLM baseline and the second generated test set (2026-11-27)

- `python baseline_llm.py export v1|gen2` then subagents (Sonnet, batch judging, one pass) then `python baseline_llm.py score v1|gen2`.
- Second generated test set: `trigger_data.py export test2 <35 databases>` (17 Spider dev, 18 AMBROSIA test; none used in training),
  questions written by Opus -> `.cache/trigdata_test2.json`, 821 questions, 227 open (E 45, O 132, X 50).

| set | questions | Sonnet baseline acc / F1 | ours (joint_F10) acc / F1 |
|---|---|---|---|
| AMBROSIA scope test, 50 DBs | 279 | 54.8 / 35.1 | 80.6 / 61.4 |
| AMBROSIA attachment test, 50 DBs | 150 | 64.7 / 62.9 | 87.3 / 80.8 |
| generated test 1 (12 DBs) | 339 | 87.0 / 74.4 | 87.3 / 78.2 |
| generated test 2 (35 DBs) | 821 | 87.1 / 71.8 | 90.5 / 82.8 |

Recall on open questions of test 2, Sonnet / ours: E 80 / 60, O 37 / 85, X 100 / 98.

The "ours" rows on the generated sets include the cue rule added the same day (`triggers.cue_present`: an
attachment trigger counts only if the question has a coordination); without it 83.8 / 74.2 and 88.9 / 80.5.
AMBROSIA numbers are unchanged by the rule.

### Data for the next (final) retraining

`joint_F10.pt` never reads a join-path trigger as open (0 of 7 test questions) although a standalone
reader on the same data does (5 of 7): with 24 open training questions the type is learned or not by
chance. `python topup_e.py` adds 3 open questions for each of the 26 join-path triggers and for 70
same-name triggers of the training databases (tag `etop`, Sonnet, 288 open questions). New mix:
`python trigger_pairs.py etop; python trigger_mix.py bal2 train train2 m2m scope etop` (35,662 pairs,
snapshot `train_data/trigger_pairs_balanced2.json`). Final command:
`JOINT_TAG=G READ_EXTRA=.cache/trigpairs_bal2.json READ_EXTRA_X=1 python joint.py train 10`.
Not adopted (no gain on a 12-minute reader): more same-table negatives (`NEAR=3`), stricter lookup tables.

## Coverage check and the trigger types it added (2026-11-28)

`site_coverage.py` measures the offline stage: Opus writes ambiguous questions for unseen databases from the
taxonomy alone (it never sees our sites), Opus then maps each to one of our sites or to none.
Pilot (15 databases, 120 ambiguous + 60 clear questions): 51% of the ambiguities had a site; with a site
the detector found 79%. Added to `triggers.py` (all read the schema only):

| trigger | kind, slot | readings |
|---|---|---|
| two named values in T | O, filter | the same one has both values / either value |
| best group in T | O, aggregate | group with the largest total or average / group of the single largest row |
| conditions joined by and with or | O, filter | A and (B or C) / (A and B) or C  (one site per database) |
| cut-off on the number of C per P | X, filter | more than a fixed number / the top few |
| cut-off on the time between dates of T | X, filter | beyond a fixed duration / the top few |
| stored c (shared name part with a detail column) | O, aggregate | read it / compute it |

Also fixed: numeric columns of two-row tables and numbers stored as text now get a cut-off trigger;
identifier columns do not; duplicate foreign keys are merged. Cue rules (`triggers.cue_present`):
attachment and two-named-values sites need a coordination, the and/or site needs both words.
Coverage after the additions: 73% (E 68, O 68, X 86).

Training data for the new types: `python topup_new.py 60` (tag `new4`, Sonnet, 2 open questions per
site, 486 open in all); `trigger_real.py 40 7` (real questions that touch a two-named-values or
best-group site are left out); `trigger_pairs.py` now also pairs every resolved question with one site
of a later-added type as "none" (`LATER=1`).
Final mix: `python trigger_pairs.py train train2 m2m scope etop new4; python trigger_mix.py bal5 train train2 m2m scope etop new4`
(58,288 pairs) and `JOINT_TAG=G READ_EXTRA=.cache/trigpairs_bal5.json READ_EXTRA_X=1 python joint.py train 10`.
Quick data checks without retraining the one model: `READER_TAG=<tag>` makes `detector.py` use a
standalone reader (`group_read.py`, 12 minutes).

### Words for columns in different tables (`related.py`, 2026-11-28, pilot)

`cross.py` finds cross-table rivals by name only. `python related.py export <db...>` (one job per database,
Sonnet) then `python related.py ingest <db...>` adds the ones with different names (pets.pet_age / student.age,
employee.city / shop.location); each becomes an ordinary `"<word>" in several tables` trigger, so the model is
not retrained. `RELATED=0` switches them off. On the 15 pilot databases (42 words) with `joint_G10.pt`:
coverage 73% -> 81% (E 68% -> 87%), detected 73% -> 78%, false alarms on clear questions 8% -> 10% (5 -> 6 of 60).
`site_coverage.py rematch` now starts a new matching round on every call (`cover_sites<n>_<tag>.json`).
Check on the two generated test sets (47 databases, 83 words, `joint_G10.pt`): test 1 unchanged (88.8 / 81.2,
false alarms 23 of 242); test 2 91.2 / 84.9 -> 91.1 / 84.8 (false alarms 47 -> 49 of 594, open E found 35 -> 36 of 45).
Adopted as a fixed offline step: run `related.py` for every new database (one LLM job per database).

### Undeclared joins by name, and a trigger waiting for the final retraining (2026-11-28)

- `triggers._fk_pairs` now also accepts an undeclared join when the child column is named after the parent table
  and the parent column is unique (flights.airline -> airlines.uid); `FK_BY_NAME=0` switches it off. On the 47 test
  databases only flight_2 changes (12 -> 16 sites); generated tests 1 and 2 are unchanged (88.8 / 81.2, 91.1 / 84.8).
- `TRIG_NEW=1` adds `each or total in <table>` (O aggregate: the value of each row, the total, or the average). It is
  off by default because no training question exists for it yet. To do at the final retraining: write questions for
  it (`topup_new.py` style), add them to the mix, and switch it on. On the pilot it would cover 2 more of the 23
  uncovered ambiguous questions.

### Fresh independent set (2026-11-28): the number that was not tuned on

`site_coverage.py gen|match|score fresh` on 11 databases outside the pilot (88 ambiguous + 44 clear questions, Opus),
`joint_G10.pt`, all current triggers: has a site 75% (E 74, O 62, X 92), detected 73% (64/88), detected given a site
82% (54/66), false alarms 9% (4/44). The pilot, on which the triggers were developed, gives 81% / 78% / 86% / 10%.
Gaps to fix with data at the final retraining: attachment with "or" ("A or B with <condition>", 4 misses over both
sets; the training questions only use "and"); `each or total in <table>` (TRIG_NEW).

### Final training data and command (2026-11-28, tag H)

- `python topup_new2.py` -> task `trigdata_new5` (60 training databases not used by `topup_new.py`, Sonnet): 2 open
  questions per site for `each or total in <table>` (three rewrites each), and for `kinds of` / `condition on` sites
  with the two things joined by "or". `python trigger_data.py build new5`; rows of `each or total` sites that the
  quantity filter (`triggers.NONQTY`) removed, or that ask about phone numbers / ids, are dropped (1,224 -> 1,141 rows).
- `python trigger_pairs.py train train2 m2m scope etop new4 new5; python trigger_real.py 40 7;
  python trigger_mix.py bal6 train train2 m2m scope etop new4 new5` -> 67,264 pairs
  (snapshot `train_data/trigger_pairs_balanced6.json`). Real questions are kept as negatives for `each or total`.
- `JOINT_TAG=H READ_EXTRA=.cache/trigpairs_bal6.json READ_EXTRA_X=1 python joint.py train 10` (and `train 11` for
  the second seed; evaluate with `JOINT_TAG=H JOINT_SEED=11`). `TRIG_NEW` is on by default from here on.

### Result of the tag-H retraining: not adopted (2026-11-28)

`joint_H10.pt` / `joint_H11.pt` (bal6, with the `new5` questions) against `joint_G10.pt`, accuracy / F1:

| Data | G10 | H10 | H11 |
|---|---|---|---|
| AMBROSIA attachment test | 90.1 / 85.1 | 84.3 / 78.6 | 85.9 / 78.5 |
| AMBROSIA scope test | 80.2 / 60.7 | 77.6 / 52.4 | 74.1 / 40.7 |
| generated test 1 | 88.8 / 81.2 | 87.0 / 78.8 | 87.0 / 79.0 |
| generated test 2 | 91.1 / 84.8 | 88.3 / 79.3 | 89.9 / 82.5 |
| AmbiQT dev / held-out / tables (F1) | 58.5 / 64.2 / 86.4 | 59.9 / 71.8 / 86.5 | 63.8 / 66.9 / 88.1 |
| AMBROSIA vague, our dev / test half (F1) | 69.1 / 67.5 | 69.3 / 68.2 | 69.0 / 63.5 |
| pilot: detected, false alarms | 78%, 10% | 78%, 10% | 74%, 7% |
| fresh: detected, false alarms | 73%, 9% | 72%, 11% | 69%, 14% |

The `new5` questions (attachment with "or", `each or total`) lowered attachment precision (85 -> 72 / 80) and did not
raise detection on the independent sets. **The current model stays `joint_G10.pt` (bal5); `TRIG_NEW` is off again.**
Two seeds of the same recipe differ by up to 12 F1 on AMBROSIA scope and 5 F1 on AmbiQT sets, so single-seed
differences of that size are not evidence. Second seed of the adopted recipe:
`JOINT_TAG=G TRIG_NEW=0 READ_EXTRA=.cache/trigpairs_bal5.json READ_EXTRA_X=1 python joint.py train 11`.

### Second seed of the adopted recipe and what it changes (2026-11-27 night)

`joint_G11.pt` (same data and command as `joint_G10.pt`, seed 11; in `checkpoints/` with checksum). Accuracy / F1:

| Data | G10 | G11 |
|---|---|---|
| AmbiQT dev / held-out / tables | 80.8/58.5, 88.5/64.2, 88.4/86.4 | 80.2/61.5, 88.8/65.7, 89.4/88.0 |
| AMBROSIA vague, our dev / test half | 83.8/69.1, 83.7/67.5 | 83.8/68.1, 83.8/67.7 |
| AMBROSIA scope test (P / R, AUROC) | 80.2/60.7 (90 / 46, 78.7) | 72.4/33.3 (85 / 21, 79.1) |
| AMBROSIA attachment test | 90.1/85.1 | 86.9/78.1 |
| generated test 1 / 2 (all sites) | 88.8/81.2, 91.1/84.8 | 85.5/77.2, 88.7/80.7 |
| LLM-baseline subsets: scope 279 / attachment 150 (all sites) | 78.9/56.9, 91.3/87.4 | 73.8/41.6, 89.3/83.7 |
| pilot: detected, given a site, false alarms | 78% (93/120), 86%, 6/60 | 78% (94/120), 85%, 3/60 |
| fresh: detected, given a site, false alarms | 73% (64/88), 82%, 4/44 | 70% (62/88), 79%, 3/44 |

**Correction of the tag-H conclusion.** G11 is as far below G10 as H10 / H11 were (attachment test F1 78.1 vs 78.6 / 78.5;
scope test 33.3 vs 52.4 / 40.7). So G10 was a favourable seed on these two sets, and the H data (bal6) is neither worse
nor better than bal5 within seed variation. The decision stands (keep the smaller recipe, bal5, `TRIG_NEW` off), but the
reason is "no measurable gain", not "attachment got worse". Report both seeds, never G10 alone.
Scope: the AUROC is stable across seeds (78.7 / 79.1) while recall at the fixed 0.5 threshold is not (46% / 21%).

### Extra measurements without LLM or training: `eval_extra.py` (results in `.cache/extra_results_G.txt`)

`JOINT_TAG=G JOINT_SEED=10|11 python eval_extra.py ordinary|locate|speed`; LLM-baseline comparison for both seeds:
`python baseline_llm.py score v1|gen2` (now recomputes features with the current sites; `.cache/baseline_compare_G.txt`).

- **Questions written for one query (seed 10 / 11).** Spider dev, 789 questions of the 12 databases with word groups:
  flagged 11.5% / 17.4% (top finding is a word group for 58 of 91 / 82 of 137). The other 8 Spider dev databases have no
  word groups yet (one offline LLM pass each). AMBROSIA clear questions, all sites: scope test 3.6% / 2.6%, attachment
  test 10.3% / 8.0%, vague test half 29.9% / 25.1% (word groups alone 11.0% / 10.8%). The extra flags on the vague set
  come from O sites firing on rewrites that name both readings ("core concepts and advanced topics" -> `kinds of`,
  49 of the trigger-only flags with G10). This is a real weakness of the `kinds of` site.
- **Is the flagged site the annotated one (seed 10 / 11).** Share of flagged ambiguous questions where the annotated
  site is among the flagged ones / is ranked first: generated test 1 89 / 88 and 76 / 76; test 2 95 / 94 and 79 / 76;
  pilot 80 / 84 and 60 / 70; fresh 87 / 94 and 73 / 77. A structural site matches by name, a word group by two shared
  elements.
- **Speed.** 45 sites per database on average (21 to 89). One question at a time: median 59 ms on one GPU (mean 114),
  about 2.1 s median on 8 CPU threads. `joint.py` now falls back to CPU when no GPU is visible.

### Pairwise margin term on the read head (2026-11-30): no gain, not adopted

`joint.py` has an optional third batch type (`PAIR_W`, default 0 = recipe of `joint_G10`): for a site with an open question and
a question naming one reading, `relu(margin - (s_open - s_named))`, `s` = log-odds of "open"; 3,236 sites, 16 pairs per step,
one pair step per four read steps. Run: `JOINT_TAG=P PAIR_W=1 PAIR_MARGIN=4 TRIG_NEW=0 READ_EXTRA=.cache/trigpairs_bal5.json
READ_EXTRA_X=1 python joint.py train 10` (29.4k steps; `.cache/joint_P10.pt`, logs `.cache/train_P10.log`, `.cache/eval_P10.log`).
- Before training: G10 already separates the training pairs (median gap 17 log-odds, 3% of pairs below margin 4).
- Same questions as the LLM-baseline table (`baseline_llm2.py`), accuracy / F1, G10 -> P10: AMBROSIA 429 q 83.2 / 70.0 ->
  81.6 / 66.9 (scope F1 56.9 -> 51.9, attachment 87.4 -> 85.2); AmbiQT 300 q 85.0 / 76.2 -> 85.7 / 77.2.
- All differences are inside the seed spread of G10 / G11 (AMBROSIA F1 70.0 / 60.1). One seed only.
- LLM baselines on these questions (Sonnet 5.5 / Opus 5.5, zero-shot; Opus on AMBROSIA with one context per part):
  AMBROSIA 58.3 / 46.9 and 87.9 / 80.5; AmbiQT 91.0 / 85.9 and 96.0 / 94.0 (AmbiQT runs not isolated per part).
  Output in `.cache/baseline2_compare_G.txt`.
- Diagnosis: on AMBROSIA scope the misses are confident (seed 10: 48 of 54 missed ambiguous questions score below 0.1) and the
  best threshold only gives F1 64.8, so the gap is generalisation to unseen wording, not the loss on the training pairs.

### Supervised contrastive batches on the read head (2026-11-30): no gain, not adopted

`joint.py`, optional batch type `scl` (`SCL_W`, default 0): 16 sites per step, per site one open, one named and one unrelated
question (hard negatives on the same site), each row encoded twice (dropout views); loss = cross-entropy + `SCL_W` x supervised
contrastive loss (Khosla et al. 2020; Gunel et al. 2021) on the L2-normalised `[CLS]` vector, temperature `SCL_T`; one such step
per three read steps. Run: `JOINT_TAG=Q SCL_W=1 SCL_T=0.3 TRIG_NEW=0 READ_EXTRA=.cache/trigpairs_bal5.json READ_EXTRA_X=1
python joint.py train 10` (30.4k steps, about 2 h; `.cache/joint_Q10.pt`, `.cache/train_Q10.log`, `.cache/eval_Q10.log`).
- Contrastive loss 4.25 -> 3.40, close to its floor for three classes in a batch of about 96 views.
- Same questions as the LLM-baseline table, accuracy / F1, G10 -> Q10: AMBROSIA 429 q 83.2 / 70.0 -> 83.4 / 70.0 (scope F1
  56.9 -> 57.8, attachment 87.4 -> 86.3); AmbiQT 300 q 85.0 / 76.2 -> 84.3 / 76.8.
- Full test sets, G10 -> Q10: scope 80.2 / 60.7 -> 78.8 / 56.5, attachment 90.1 / 85.1 -> 85.3 / 78.5. One seed, not tuned
  (temperature, weight). Confident misses on scope unchanged (52 of 54 missed ambiguous questions below 0.1).
- Both loss variants (margin, contrastive) leave the result inside the seed spread: the training questions are already
  separated, the gap is wording the training data does not contain.

## Verification of the offline stage (started 2026-12-01; the main track from now on)

### Execution check of sites: `site_verify.py` (no LLM, no model)

`python site_verify.py run` executes one probe per reading and labels each site different / same (readings give the same
result on this database) / empty (a reading never returns anything) / unchecked; results in `.cache/site_verify.json`.
Probes exist for element sites with column readings, "rows of A or distinct B", and scope ("every P or Q through T").
552 databases (152 Spider, 83 AmbiQT variants, 317 AMBROSIA), 21,131 sites, 7,924 checked (37%).
- Element word groups (LLM): different on Spider 1,629 of 1,728 checked (94%); same 7, empty 92.
- Rows or distinct: same on 27% (Spider) and 68% (AMBROSIA) of the sites: no B repeats in A.
- Scope: the collective reading is empty for 187 of 216 sites on Spider (87%); on the 50 AMBROSIA scope databases every
  database keeps a site labelled different (51 different, 3 same, 15 empty).
- AmbiQT: 42 of 45 column-synonym variants have a word group whose columns hold identical values, i.e. the benchmark's
  ambiguity is between copies of one column and does not change the result.
- Dropping same / empty sites, `joint_G10` outputs from cache (groups + triggers, fixed 0.5): Spider dev false alarms 11.5% ->
  11.4%; AMBROSIA scope 78.9 / 56.9 and attachment 91.3 / 87.4 unchanged; AMBROSIA vague test 70.8 / 56.3 -> 75.4 / 59.3
  (false alarms 30.8% -> 23.3%, recall 75 -> 72); AmbiQT held-out F1 59.8 -> 11.3, tables 84.9 -> 63.1 (expected: see above).
- Not adopted as a filter yet. Open: probes for the remaining site types (63% unchecked), why recall drops 3 points on
  AMBROSIA vague, and whether "same" sites are reported as harmless instead of dropped.

### All probes, and coverage against AMBROSIA gold: `site_verify.py`, `gold_coverage.py` (2026-12-01)

Definition fixed by the user: a question is ambiguous only if its readings give different results on the database.
- `site_verify.py` now has probes for every rule type except join paths and the and/or site (93% of all sites checked).
  Spider (152 databases, 48 sites each): pass 78%, same 7%, empty 8%, unchecked 7%. AMBROSIA (317 databases, 33 sites each):
  pass 59%, same 22%, empty 11%. Largest failing types on Spider: scope 197 of 216, both-values 127 of 389, best group 95 of 290,
  rows-or-distinct 208 of 696, cut-off 233 of 1,832. First version of the results kept in `.cache/site_verify_v1.json`.
- `gold_coverage.py` (AMBROSIA test, 1,143 ambiguous questions whose gold queries return different results; 99.6% of all do):
  a site accounts for the difference between the gold queries for 96.7%; 96.4% after dropping same / empty sites.
  By type covered / verified: vague 95 / 95 (2cols 232 of 246, 2tabs 120 of 123), scope 97 / 96, attachment 98 / 98.
  The check removes a third of the AMBROSIA sites and costs 0.3 points of coverage.
- Detection with same / empty sites dropped (`joint_G10` outputs from cache): Spider dev false alarms 11.5% -> 11.2%;
  AMBROSIA scope unchanged (78.9 / 56.9); attachment 91.3 / 87.4 -> 92.0 / 88.2; vague test 70.8 / 56.3 -> 76.7 / 60.3
  (false alarms 30.8% -> 21.4%; the true detections lost were flagged through a site unrelated to the gold ambiguity).
- Caveat: the rule types for scope and attachment were designed on the AMBROSIA few-shot split and the word-group
  construction on our development half of the vague test databases, so this coverage is not from unseen data.

### Independent proposer and pooled blind judging (2026-12-01, pilot on 12 AMBROSIA test databases)

`site_propose.py`: an LLM (Sonnet) that never sees our sites lists the sites of a database directly; three runs (`r1`, `r2`
with the database name shown, `r3` with name and job id withheld). `site_judge.py`: the sites of all sources are pooled,
shuffled and judged blind by Opus (real or not, reason, duplicate of an earlier one); 596 sites, 12 jobs.
A site counts as valid if judged real and not same / empty in the execution check (the user's definition).
- Ours after the execution check: 17.1 sites per database, 68% valid, recall of the pooled valid sites 76% (pool 15.0 per database).
  One LLM run: 9.8 sites, 56% valid, recall 34%. Three LLM runs merged: 26.2 sites, 53% valid, recall 46%.
- Without the execution check ours is 23.4 sites, 57% judged real. The check drops 76 of our sites: 56 judged not real, 20 judged real.
- Two LLM runs share about 57% of their sites. LLM sites: 82-87% pass the execution check.
- AMBROSIA gold does not separate the methods here: all 17 gold questions of the 12 databases are covered by ours and by every LLM run.
- Valid pooled sites we miss (44): element sites across tables with different column names (24; `related.py` was not run on
  these databases), other (15; some are our rows-or-distinct / cut-off sites that the judge did not mark as duplicates), attachment (5).
- Caveats: one judge, no human calibration yet; small databases; the pool only holds what the two methods found.

## Open-proposal step: does asking an LLM for more sites help? (2026-12-01)

Scripts: `site_propose.py` (`PROMPT2`, `export_for`, typed sites), `site_open.py` (`recover`, `new`, `match`, `score`, `judge`, `judged`).
Databases: the 11 "fresh" databases of `site_coverage.py` (88 ambiguous questions written by Opus, 66 had a site = 75%).
All LLM jobs by Sonnet subagents, judging by Opus. The fresh set has now been inspected, so it is a development set from here on.

1. Cross-table words (`related.py`) on the 12 pilot databases of the judging: 17 sites added, 9 of the 44 missed valid sites
   recovered, pooled recall 76% -> 81%. Of the 35 still missed, several are our own sites that the judge did not link
   (cut-off, rows or distinct, both or either).
2. Proposer with the first prompt (types element / scope / attachment / other), one run: 11.7 sites per database, 5.0 new
   after the execution check, 45 of 55 unchecked ("other"). Question coverage 75% -> 88% (matching by Sonnet).
3. Proposer with typed sites (`PROMPT2`: + count, cutoff, either_both, stored), so that a proposed site is compared with ours
   by structure and gets the same execution check. Two runs.
   - Share of the proposed sites that we already have: all 82%; attachment 100%, either_both 97%, cutoff 95%, count 92%,
     element 69%, scope 67%, stored 57%.
   - New sites after the check: 2.5 (run 2), 2.8 (run 3), 3.9 for both runs (the second run adds 12 to 16 of 43).
   - Question coverage 75% -> 82% (72 of 88).
   - Blind judging (Opus, new sites mixed with as many of ours): new sites 23% real (10 of 43; element 20%, other 9%, stored 2 of 2,
     cutoff 2 of 2), ours 69% (37 of 54). Real new sites: 0.9 per database.
   - Keeping only the new sites judged real: coverage 75% -> 77% (the two gains are stored / computed pairs with unrelated names:
     accounts.balance and the sum of transactions.amount).
4. Rules over a chain of keys (`TRIG_PATH=1`, default off): count over two or three keys, both / either through a linking table
   to a table further up. 49 sites on the 11 databases, 34 pass the check, 1 more question covered (76%).

Reading: with matching by structure, an LLM asked directly finds few valid sites that the pipeline does not have (about 1 per
database, against about 31 valid ones of ours). The 88% of the first prompt came from loosely described "other" sites that the
judge rejects. The questions still without a site are specific compositions (percentage times population, started in or
active during, same row or any row) and both / either cases where no row has both values.
Open points: (a) the question writer and the site judge (both Opus) disagree on some sites, so the questions need a human check;
(b) the execution check calls a site "empty" when one reading returns nothing for every value; by the definition "readings give
different results" such a site still counts.

## Exclusive groups with probe queries: one representation, one test (2026-12-02)

Terms: an EXCLUSIVE GROUP (earlier text and file names say "site") is one decision of a query that the database leaves open;
its members are mutually exclusive intents; the INTENT SPACE of a database is the set of its groups. Element / Operation /
Extent only say which part of the query the members differ in (a column, table or join; grouping, counting or the range of a
condition; a constant).

`group_probes.py`: every group, from a schema rule or an LLM word group, gets its members written as probe queries (the same
query with only that decision changed, values filled in from the data), and one test admits it: run the members and compare.
Outcomes: different | different, one empty | partly same | same | unchecked. Results with the probes: `.cache/group_probes.json`.

    python group_probes.py run | report | compare

552 databases, 21,147 groups:
                 groups/db  different  different, one empty  same  unchecked
  Spider (152)        48.0       84%                    4%    9%         2%
  AmbiQT variants (83) 40.3      76%                    4%   17%         3%
  AMBROSIA (317)      33.2       57%                    8%   32%         3%
Unchecked is now only the group "conditions joined by and with or" (one per database, no schema element) and a few SQL errors
(before: 7%). Join-path groups are checked for the first time (Spider 86% different).
Scope ("every"): the member "common to all" is empty for 88% of the Spider groups; 47 of the 50 AMBROSIA scope databases have
a scope group with outcome different.

Against the earlier hand-written checks (`site_verify.py`), same 21k groups: 13,251 different in both, 3,020 same in both;
899 different -> same (cut-off groups now need three distinct values: with two, "large" can only mean the larger one);
277 same -> different and 261 empty -> different (bug fixed: the key between two tables was sometimes taken from joins inferred
from the data, e.g. concert.concert_id = stadium.stadium_id; declared keys are used first now, also in `site_verify.fk_between`).
The earlier "rows or distinct" and scope numbers were affected by that bug.

AMBROSIA gold coverage on the 512 test questions of databases with built groups: all groups 96.7%, groups that pass 95.3%
(vague 95.4%, scope 92.5%, attachment 100%).

### Probe test in detection, and duplicates (2026-12-02)

`detector.py`: `SITE_VERIFY=1` drops groups with outcome same, `SITE_VERIFY=2` also "different, one empty" (default 0: caches).
`filter_eval.py` applies the same filter to cached outputs of checkpoint G10 (accuracy / F1, recall, false alarms on clear questions):
                                 no filter               drop same               drop same + one empty
  AMBROSIA vague, dev half       70.7 / 57.0 R78 FA32    72.1 / 56.8 R73 FA28    76.8 / 60.7 R72 FA22
  AMBROSIA vague, test half      70.9 / 55.6 R73 FA30    72.3 / 56.2 R71 FA27    76.0 / 59.3 R70 FA22
  AMBROSIA scope (153)           85.0 / 71.6 R57 FA1     unchanged               unchanged
  AMBROSIA attachment (108)      88.0 / 82.7 R86 FA11    unchanged               unchanged
  AmbiQT held-out columns        86.0 / 59.8 R71 FA12    81.0 / 12.1 R9  FA7     same
  AmbiQT tables                  86.8 / 84.9 R85 FA12    55.6 / 11.6 R7  FA6     same
  our generated test questions   88.8 / 81.2 R85 FA10    83.5 / 69.6 R66 FA10    84.1 / 70.3 R66 FA9
AmbiQT: its alternatives are copies with equal contents, so under "different results" its positive labels are not ambiguous
and the filter removes them (recall 71 -> 9, 85 -> 7).  Our generated questions: 18 lost detections, all on groups that are
"same" on the small databases they were written for (11 rows-or-distinct with no repeated key, 4 cut-off, 3 equal columns):
those questions were written from the schema without looking at the data.
Duplicates by probes (two passing groups of one database that share two probe queries): Spider 4.7%, AmbiQT variants 4.4%,
AMBROSIA 2.8%; 504 of 610 are two LLM word groups over the same pair of columns.

### Two layers, merged duplicates, LLM-written probes (2026-12-02)

Decision (user, 2026-12-02): an exclusive group has two layers.
  Layer 1  the group and its probe queries: built once per database (schema rules + offline LLM).
  Layer 2  ACTIVE or not: the probes return different results on the data as it is now (`group_probes.verify`, no LLM;
           rerun when the data changes).  `detector.py`: `SITE_VERIFY=1|2` applies layer 2 at decision time.
Test labels follow layer 2: a question is ambiguous only when its group is active on the database.

Duplicates (`python group_probes.py merged`): groups with equal probe sets are one group (cue names joined); a group whose
probes are contained in another group with the same cue name is dropped.  Groups under different cue words that only overlap
stay separate.
                    groups/db -> merged   passing/db -> merged   distinct probe queries/db
  Spider              48.0 -> 46.8 (-2.4%)   42.5 -> 41.5            79.8
  AmbiQT variants     40.3 -> 38.4 (-4.8%)   32.3 -> 31.4            60.5
  AMBROSIA            33.2 -> 32.9 (-0.8%)   21.6 -> 21.4            40.5
True duplicates are few; most pairs that share probes are nested word groups under different words.

Generated test questions with layer-2 labels (`filter_eval.py`, G10 cached): 20 of the 97 "open" questions are on a group
that is not active on their database and become clear.
                                             no filter              drop same              drop same + one empty
  labels from the schema (97 ambiguous)      88.8 / 81.2 R85 FA10   83.5 / 69.6 R66 FA10   84.1 / 70.3 R66 FA9
  labels from the data   (77 ambiguous)      82.9 / 68.1 R81 FA16   88.2 / 75.6 R81 FA10   88.8 / 76.5 R81 FA9
With labels and filter on the same layer the accuracy is unchanged (88.8 -> 88.2); mixing the layers costs 5 to 6 points.

Probes written by an LLM for groups an LLM proposed (`group_llm_probes.py`, 11 development databases, the 43 new groups of
the open-proposal step, Sonnet writes one question and one query per reading, 11 jobs, 86k tokens):
  probe test          judged real (10)   judged not real (33)
  different                  9                 20
  same / partly same         1                  9
  no probes could be written 0                  4
The probe test removes 13 of 33 invalid proposals and 1 of 10 valid ones (precision 23% -> 31%).  The 20 invalid ones that pass
are pairs of unrelated columns ("pay": employees.wage / menuitems.price): the results differ, but no natural question leaves
that choice open.  So admission needs two tests: the probes differ (execution, free) AND one wording plausibly leads to every
member (language; today the strength judge of the LLM word groups).  The probe test alone is necessary, not sufficient.

How much layer 2 moves with the data (`data_change.py`): every table is cut to a random half of its rows ("earlier"), the
probes are rerun, and the outcome is compared with the full database ("later").  Groups and layer 1 are unchanged.
                        same status   inactive -> active   active -> inactive
  Spider   (7,293)         93.5%            5.7%                 0.5%
  AMBROSIA (10,510)        97.5%            2.2%                 0.1%
The changes are almost all in three types: cut-off (a column gets a third distinct value), rows or distinct (a key gets a
repeated value), best group (a tie breaks).  Element groups almost never change (5 of about 6,000).  So layer 2 is needed
for Operation and Extent groups, and a rerun of the probes after a data load is enough.

### Third source: BIRD dev (2026-12-02)

User chose BIRD.  The 11 dev databases were already on this machine; `data/bird_dbs` holds a tables.json with ids `bird__<db>`
and links to the sqlite files (no copy; `bird__` avoids the clash with Spider's formula_1).  No code change was needed.

Schema rules + probe test, all 11 databases (2 MB to 570 MB, at most 70 s per database): 726 groups, 66 per database;
different 92%, different with one empty 2%, same 4%, unchecked 2%.  No two groups share a probe set.
375 of the 726 are cut-off groups (one per numeric column; european_football_2 alone has 157 groups): on wide tables this rule
dominates the intent space.  Open point: one cut-off group per column, or per table.

LLM word groups, pilot on the 3 small databases (toxicology, superhero, student_club; `build_db.py`, Sonnet, 40 jobs in 3
rounds, about 195k tokens): 1 + 6 + 15 groups, all 22 with outcome different (e.g. superhero "name": superhero_name / full_name;
student_club "expenditure": budget.spent / expense.cost).  Results: `.cache/group_probes_bird_rules.json` (rules, 11 dbs),
`.cache/group_probes_bird_pilot.json` (rules + word groups, 3 dbs).
Remaining 8 databases: 73 jobs pending for round 1, about 100 in all.

BIRD, all 11 databases (2026-12-02; `build_db.py` Sonnet, 3 rounds; `.cache/group_probes_bird.json`):
917 groups (83 per database: 191 LLM word groups, 726 from schema rules); probe test: different 93%, one empty 1%, same 4%.
Coverage (`site_coverage.py gen|match bird`: Opus writes 8 ambiguous + 4 clear questions per database without seeing the
groups; Sonnet matches): 57 of 88 = 65% (E 30/40, O 15/30, X 12/18); development databases had 75%.
The 31 uncovered, by pattern (all general, none specific to BIRD):
  7  average of per-group values vs pooled value; latest record vs any / average over a history table
  5  rows vs distinct values of a column of the SAME table, or the link is not a declared key (BIRD declares few keys)
  4  stored number vs computed, where the stored one is a row or a column with an unrelated name
  5  cut-off on a text-typed time / duration, on a derived quantity, or matcher wanted a "top few" reading
  4  which VALUES of a column a word covers (withdrawal: VYDAJ or VYBER; member: all or not 'Inactive')
  6  other element choices through a second path (client district vs branch district; votes cast vs received)
Detection (`bird_eval.py`, checkpoint G10, fixed rule, GPU 2 for about 10 minutes):
  written questions: recall 55/88 = 62%, false alarms 5/44 = 11% (with the probe filter: the same)
  BIRD dev's own 1,534 questions flagged: 29.1%, with the probe filter 27.3% (9% toxicology to 42% card_games);
  281 of the 419 flags come from LLM word groups.  BIRD questions are not labelled for ambiguity and many rely on the
  "evidence" hint, so this is an upper bound on false alarms (Spider's real questions: 10 to 12%).
Tokens for this step: construction about 760k (Sonnet, 131 jobs), questions 185k (Opus), matching 178k (Sonnet).

## Ontology-style representation and embedding match, first checks (2026-12-02, `onto_eval.py`, no LLM)

Question: would hanging exclusive groups on ontology concepts (terms with mapped columns, as in NVIDIA Auto Ontology) and matching
questions to them by embedding be better than the flat list of groups scored by the trained model?

- **One concept by structure is not an admission test.** 97 blind-judged groups (11 dev databases): judged real 49% when all members
  are in one table (20/41), 48% when the member tables are linked by declared keys (15/31), 48% when they are unrelated (12/25).
  On the 43 LLM-proposed groups: probes differ 30% precision, plus one concept 33% and it loses 3 of the 9 real ones.
  Real groups often span unrelated tables (the same word in two tables); invalid ones often sit in one table.
- **Embedding match as retrieval** (bge-large, question against the stored group text; the group the matcher assigned is the target):
  in the top 5 for 70% (pilot, 28 groups/db), 70% (fresh, 46), 61% (BIRD, 83); top 10: 87 / 79 / 70%. Operation groups are worst
  (BIRD 40% in the top 10). Adding BIRD's human-written column descriptions to the group text made it worse (47% in the top 5).
- **Embedding alone as the detector**: area under the curve 0.51 (best similarity) and 0.57 (margin) on the 132 written BIRD
  questions; the trained model has 0.79.
- **Embedding top-k, then the trained model** (BIRD): k=10 gives 16.3% of BIRD dev flagged, recall 50%, false alarms 7%;
  all groups 29.1% / 62% / 11%. Flags and recall fall together; no k keeps the recall.
- Not tested: concepts written by an LLM (a term layer with descriptions and synonyms). That needs LLM jobs.

## Gap rules, BIRD validity, BIRD flags, concept-layer pilot (2026-12-02)

**Gap rules** (`triggers.py`, flag `TRIG_GAPS=1`, off by default so the trained model's groups are unchanged; probes in `group_probes.py`):
- links confirmed by the data: the same identifier column name in two tables, unique in one, at least 95% of the other's values found in it.
  The loader counts distinct values only up to 5000, so keys of large tables were not recognised as unique; `_distinct` counts exactly.
- rows of a table or the distinct values of one of its name / identifier columns; latest row or all rows of a table that keeps dated
  rows per thing of another table; average pooled or per group; stored count (name ends in "count") or computed.
- BIRD: +76 groups (7 per database), 71 with different probe results. Dev databases: +0.8 (fresh) and +2.3 (pilot) per database.
- Coverage on BIRD after re-matching the 31 uncovered questions against the new groups (task `cover_match2_bird`):
  57/88 -> 64/88 = 73% (Operation 15/30 -> 22/30); 62/88 with groups active on the current data.
- Dropped after judging: distinct values of a category column (2 of 12 judged real); latest / all with a non-link owner column.
- The trained model has never seen the new group texts; detection on them is not measured.

**Validity on BIRD** (`bird_validity.py`, blind judge Opus, 273 groups sampled by type, not proportional): 70% judged real.
LLM word groups 68% (n 60), existing rules 76% (n 151), first version of the gap rules 56% (n 62).
By type: both values / either 95%, best group 85%, pooled / per group 85%, cut-off 79%, attachment 77%, rows or distinct 71%,
same word in several tables 62%, latest / all 53% (8/11 after tightening), stored / computed 40% (n 5), scope "every" 20% (n 5),
distinct of a column 19%. Probes same: 41% judged real (n 17); probes differ: 70%.

**What the 27% flag rate on BIRD dev is** (60 flagged questions, 6 databases, judge sees question, hint and SQL):
not open 45 (75%), open and settled by BIRD's hint 8 (13%), open and not settled 7 (12%). Weighted by what fired (280 word groups,
139 rules): about 73% false alarms, so about 20% of BIRD dev questions are false alarms and about 7% are open. Typical false alarm:
the question does not touch the group at all, or names one member directly.

**Concept layer written by an LLM** (`onto_terms.py`, 3 BIRD databases, one Sonnet job per database: terms with description,
synonyms, mapped columns; a term with two or more columns is an Element group): 108 terms, 71 groups.
Judged real 45% (19/42) against 60% (25/42) for our word groups on the same databases; 14 of the term groups' 23 failures are
"same result" (a term maps a key and the columns that reference it). Independent Element ambiguities covered: terms 9/14, ours 13/14.
About 30k tokens per database against about 70k for our construction.

## What fires on BIRD dev: free analysis (2026-12-03)

`bird_fa.py touch | judged | types | parts` (no LLM, no GPU; reads `.cache/bird_feats.pkl`, probe filter on).

- 419 of 1,534 BIRD dev questions are flagged (27.3%). Word groups alone flag 20.5%, rule groups alone 9.5%.
- Reference SQL against the firing group: for 30% of flagged questions no firing group has an element in the SQL, for 59% one
  element, for 11% two or more. On the 60 judged flags, "no element in the SQL" is a false alarm in 16 of 18 cases, "one element" in 22 of 32.
- Not concentrated: 187 of 917 groups fire at least once; the top 20 give 41% of firings. No dependence on question length.
- The read head is the source. For word groups that fire with no element in the SQL, the read head says open (>= 0.5) in 84% of
  cases (mean 0.81). Other combinations of the same parts do not help: requiring both parts lowers BIRD to 20.1% but costs recall on
  every set (AMBROSIA dev 78% -> 66%).
- Number of groups matters as much as the error per pair. Clear questions, per (question, word group) pair fire rate and groups per database:
  BIRD dev 1.41% x 18.1 groups -> 20.5% flagged; AmbiQT dev 0.87% x 11.2 -> 8.8%; AmbiQT held-out 0.53% x 9.1 -> 4.0%.
  Rule groups: BIRD 0.21% x 65 -> 9.5%; AmbiQT 0.13-0.18% x 21-33 -> 3%. Over 69 databases the flag rate rises with the number of groups
  (correlation 0.54; 3.6% for 10-25 groups, 15.8% for 50-100).
- Groups the blind judge called not real rarely fire: word groups 0.31% of questions per group against 3.08% for real ones
  (10 of 178 firings); rule groups 0.33% against 0.54% (16 of 93). So 94% of word-group firings and 83% of rule-group firings
  come from groups judged real. Admission errors cost little online; the false alarms are valid groups on questions that do not leave them open.
- Training data: of 79,682 'none' rows from real questions, 11.2% are hard (question shares a content word with the group's
  words and the SQL uses the group's table); a run samples 7,915 rows, so about 890 hard ones. For open rewrites the 'none' group
  is always on other tables. `hard_none.py` builds 4,000 hard rows of the first kind (and 1,267 same-table rows for rewrites, which
  carry label noise and are not used yet) from the same data. `hard_pilot.py` continues G10 for 1,500 read steps with 8 hard rows per batch.

### Hard 'none' rows, small check (2026-12-03, GPU 2 then GPU 7, about 65 minutes in total)

Continue G10 for 1,500 read steps (lr 5e-6): V = 8 hard rows per batch (the 4,000 rows ran out after 500 steps), W = control without them.
Fixed rule 0.5, probe filter on.

| | G10 | W (control) | V (hard rows) |
|---|---|---|---|
| BIRD dev flagged | 27.3% | 23.9% | 19.3% |
| by word groups (per pair) | 20.5% (1.41%) | 18.1% (1.23%) | 12.0% (0.79%) |
| BIRD written: recall, false alarms | 55/88, 5/44 | 54/88, 6/44 | 53/88, 6/44 |
| judged flags still flagged: false alarms, open | 45/45, 15/15 | 36/45, 13/15 | 31/45, 10/15 |
| AMBROSIA dev: recall / precision, area under the curve | 78 / 67, 84.8 | not run | 71 / 69, 83.8 |
| AmbiQT dev: recall / precision, area under the curve | 66 / 50, 83.4 | not run | 57 / 53, 83.8 |

Reading: the hard rows halve the per-pair fire rate of word groups on BIRD, beyond what extra steps do, at 2 of 55 written ambiguous
questions. On the two development sets the area under the curve does not move and recall falls 7 to 9 points for 2 to 3 points of
precision: there the model becomes more cautious rather than better at telling open from not open. The share of flagged BIRD questions
whose SQL uses no element of the firing group stays at 29-30%. Not adopted; checkpoints `.cache/joint_V10.pt`, `.cache/joint_W10.pt` are pilot files.

### Written cue-word questions, small check (2026-12-03, GPU 6, about 35 minutes)

`hard_gen.py` (task `hard_none_gen`, Sonnet, 19 training databases, 132 groups, about 238k subagent tokens): 472 questions that contain
a cue word but do not concern the group (label none) and 236 that contain a cue word and pin one member (label named); Spider's
formula_1 was skipped because BIRD dev has a database of that name. X = continue G10 for 1,500 read steps with 4 of these rows per batch.

| | G10 | W (control) | V (mined hard rows) | X (written rows) |
|---|---|---|---|---|
| BIRD dev flagged | 27.3% | 23.9% | 19.3% | 18.2% |
| BIRD written recall (Element part) | 55/88 (24/40) | 54/88 (23/40) | 53/88 (22/40) | 47/88 (17/40) |
| judged flags still flagged: false alarms, open | 45, 15 | 36, 13 | 31, 10 | 26, 11 |
| AMBROSIA dev: area under the curve, recall at 0.5 | 84.8, 78% | - | 83.8, 71% | 77.9, 61% |
| AmbiQT dev: area under the curve, recall at 0.5 | 83.4, 66% | - | 83.8, 57% | 84.4, 62% |

Reading: the written rows lower BIRD flags as much as the mined ones but lose 7 of 24 Element questions on BIRD and 7 points of area
under the curve on AMBROSIA dev. Neither kind of row is adopted. The checkpoint stays G10. Pilot files: `.cache/joint_{V,W,X}10.pt`,
`.cache/bird_feats_{V,W,X}10.pkl`, `.cache/detfeats_{V,X}10_*.pkl`.

### Flag rate estimated from the groups of a database (2026-12-03, `flag_estimate.py`, free)

Fire rate per (clear question, group) pair measured per group type on one source, then for each database of the other source
expected flag rate = 1 - prod over types (1 - rate)^count. 69 databases with 20+ clear questions (BIRD 11, Spider-based 58).

| tested on BIRD (observed mean 26.8%) | predicted mean | mean abs error per database | correlation |
|---|---|---|---|
| same rate for every database | 6.8% | 20.0 points | 0 |
| number of groups only | 18.9% | 11.6 | 0.25 |
| number of groups per type | 22.3% | 8.3 | 0.42 |

Tested on the Spider-based databases with BIRD rates (observed 6.8%): 15.4% predicted, error 9.3 points, correlation 0.53.
So about 15 of the 20 points between BIRD and the other sources follow from how many groups of which type a database has; the
per-database estimate is rough. Fire rate per pair by type, all databases: strong word groups 2.22%, best group 0.73%, same word in
several tables / join path 0.49%, two named values 0.41%, attachment 0.03%, cut-off 0.02%, weak word groups 0.

## Which word groups count as strong (2026-12-04, `strength_check.py`)

Checkpoint G10, fixed rule 0.5, open part unchanged; only the strength part of a word group's score is replaced
(probe filter on BIRD only).  `python strength_check.py rules` (free) and `export` / `ingest` / `third` (task `strength_rejudge`).

Rules on the stored strength (recall / false alarms on clear questions):
                                     BIRD dev   BIRD written    AMBROSIA dev   AmbiQT dev    AMBROSIA test
  current (strength / scale >= 0.5)   27.3%     62% / 11.4%     78% / 13.2%    66% / 17.8%   75% / 30.8%
  >= 0.7                              21.4%     56% / 11.4%     73% / 13.2%    63% / 16.4%   71% / 29.5%
  >= 0.9                              14.9%     49% /  9.1%     61% /  9.9%    62% / 14.5%   65% / 28.7%
  >= 0.5 without the database scale   22.9%     57% / 11.4%     59% / 10.7%    62% / 15.5%   56% / 27.6%
  at most 5 strongest per database    19.2%     52% / 11.4%     78% / 13.2%    63% / 16.8%   74% / 30.7%
  no word groups                       9.5%     41% /  6.8%     12% /  8.3%     3% /  3.9%   20% / 22.2%
Every rule trades flags for recall at about the same rate; none separates the false alarms.

Relation judge asked again (verify3 prompt, Sonnet through subagents, 11 BIRD databases, 191 word groups, about 160k tokens):
same side of 0.5 as the stored judgement 78%, correlation 0.76, mean absolute difference 0.14.
Of 101 groups strong under the current rule the new judge agrees on 77.
  current and new judge >= 0.5:  BIRD dev 24.6% flagged, written recall 60% (53/88), false alarms 11.4%
  new judge alone:               27.7%, 62%
Requiring both removes 2.7 points of flags for 2 points of recall: the groups that cause the flags are mostly groups both
judges call strong.  Not adopted.  The strength judgement is not where the BIRD false alarms come from; the read head is.

## Rebuild stability of the LLM word groups (2026-12-05, `rebuild.py`)

The proposal step (PROPOSE then COMPLETE, `groups.py`) was run again from scratch twice for the 11 BIRD databases (Sonnet through
subagents, each run in its own context, about 480k tokens) and compared with the stored build.  Rule groups are deterministic.
`python rebuild.py export 1 2` (twice: proposal, completion) | `score` | `more`.

- Groups per build: 173 (stored), 209, 192.
- A stored group is found again (two members in common) by both new runs for 80%, by one for 14%, by none for 6%.
  With exactly the same members: 39% / 21% / 40%.  So the decision is stable and its member list is not.
- Pairs of elements that share a group: Jaccard between two builds 0.42 to 0.48.  Elements that are in some group: 0.73.
- Decisions over the three builds (groups linked by two shared members): 186; in three builds 102, in two 34, in one 50.
  Chao2 estimate of the total 209: one build holds 61% of it, three builds together 89%.
- Validity (blind judge, 53 stored groups that were judged): same members in both new runs 21/26 real (81%), in one 8/13 (62%),
  in none 7/14 (50%).  Small sample; the direction is that an exactly reproduced group is more often real.
- Written Element questions on BIRD (40; a build covers a question when one of its groups holds two of the question's elements):
  stored 26, run 1 32, run 2 25; all three 22; at least two builds 29; any build 32.
  Of the 27 questions the judge matched to a stored word group, 22 are covered by both new runs and 24 by at least one.
- Consequence for the pipeline: one LLM pass is a sample of the word groups, not the whole set.  Building K times and keeping
  the union (with the number of builds a group appears in as a confidence value) is the candidate change; its effect on the flag
  rate is not measured yet (new groups need strength judgements, probes and model scores).

## The intent space as a typed graph (2026-12-05, `intent_graph.py`, no LLM)

Nodes: table, column, concept (cue word), decision (exclusive group), reading (member, with its probe query).
Edges: column in table, table fk table, concept evokes decision, decision has reading, reading uses element, decision involves
element, decision same_probes decision.  `python intent_graph.py export <db> | stats all | gaps`.

                    tables  columns  decisions  active  readings  columns in an active decision  duplicate pairs
  Spider (152)         5.2     27.6       48.0    42.5     101.9                            73%              6.4
  AmbiQT variants (83) 4.5     24.4       40.3    32.3      83.6                            66%              2.0
  AMBROSIA (317)       5.4     22.0       33.2    21.6      68.0                            53%              1.1
Tables with an active decision: 98 to 99%.

Where the missing groups are (`gaps`; 296 written ambiguous questions of the three written sets, 69 without a group):
for 65% of the questions without a group every element the question writer named is already inside an active decision,
for 26% some, for 9% none.  So a missing group is mostly a missing kind of decision on elements the graph already holds
(Operation: 22 of 32 have all elements inside), not a part of the schema the construction never reached.

## Second annotator on the 50 calibration items (2026-12-05)

`calibration/site_labels_50_model.csv`: the 50 items labelled by the assistant model (not a human; the human column of
`site_labels_50.csv` is still empty).  Against the blind Opus judge on the same 50: agreement 80%, Cohen's kappa 0.60;
judged real 56% (this annotator) and 48% (Opus judge).  Disagreements: cut-off on a count (2), "name" over several tables (3),
rows or distinct (1), best group (1), others (3).

## Union of three builds, end to end on BIRD (2026-12-05, `union_build.py`)

Decisions found only by the two new builds were added to the stored word groups (76 groups; 37 of them found by both new
builds), judged by the same two strength judges (task `union_judge`, Sonnet, about 135k tokens), probed and scored by
checkpoint G10 (GPU 2, about 2 minutes).  All 76 pass the probe test; only 13 are strong (17%, against 53% of the stored groups).
                                               BIRD dev flagged   written recall   written false alarms
  stored build                                      27.3%             55/88              5/44
  union of three builds                             28.6%             57/88              6/44
  union, added groups found by both new builds      27.3%             57/88              6/44
What changes between builds is mostly weak groups, which the strength judges already keep from firing.  One build is
enough for detection on BIRD; several builds are worth their cost for the confidence value and the coverage estimate, not for recall.

## Comparison points from the literature (2026-12-05, `reports/Intent space ontology and ambiguity SOTA.md`)

PRECISE-LLM (rules over a dependency parse, no LLM, preprint): AMBROSIA 1,149 ambiguous / 2,670 clear, P 0.627 R 0.731 F1 0.675,
clear questions flagged 18.7%; recall attachment 0.844, scope 0.918, vague 0.408.  Ours on the test parts (G10): attachment R 86 FA 11,
scope R 57 FA 1, vague R 75 FA 31 (P 0.450 F1 0.563 on 373 / 1,118).  Not the same split; a run on its 128 / 295 held-out split is open.
IntentRL-4B (131 / 309 test): ambiguous recall 82.4, precision 77.5 (execution-based, not a question-level flag).

## Same split and full test set as the rule-based detector PRECISE-LLM (2026-12-05, `precise_compare.py`)

Question-level flag, checkpoint G10, fixed rule 0.5.  Scope / attachment databases have rule groups only (no word groups built).
                                    P      R      F1    clear questions flagged
  few_shot_examples (128 / 295)   0.773  0.719  0.745   0.092      PRECISE-LLM: 0.629  0.688  0.657
  test (1,149 / 2,670)            0.636  0.674  0.655   0.166      PRECISE-LLM: 0.627  0.731  0.675  0.187
  test, by type (recall, flagged) attachment 0.874, 0.103 | scope 0.464, 0.036 | vague 0.753, 0.308
  PRECISE-LLM recall by type      attachment 0.844        | scope 0.918        | vague 0.408
The few-shot split is our development data; the test split is where PRECISE-LLM set its thresholds.  On the test split the two are
level overall; we are far ahead on vague, level on attachment and far behind on scope.
Scope misses (450 ambiguous test questions): a scope group exists and its cue is found for 99%; the read head is below 0.5 for 53%.
Cause in the training rows (`trigpairs_bal5.json`, scope groups): questions with "each" are labelled open 2 times and named 400 times,
with "every" open 26 and named 217.  AMBROSIA labels "each / every" questions ambiguous (78/153 "every" and 123/283 "each" are flagged).
The training questions treat "each" as the distributive reading; this is a labelling choice of the written data, not a missing group.

## Operation questions without a group, by the kind of decision they need (2026-12-05; 32 questions of the three written sets)

  count rows or distinct things                       8    kind exists (rows or distinct), not instantiated on these elements
  both conditions on one row / thing, or either       7    kind exists (both values / either)
  stored value or computed from detail rows           5    kind exists (stored / computed), only for columns named "...count"
  pooled or per group (average, share, best group)    4    kinds exist (pooled / per group, best group)
  unit value times quantity or the value alone        2    new kind
  one each: all or any of a set, direction of a pair, rows without a match, list or total, interval overlap, final or any stage   6
24 of 32 need a kind the rules already have; the rule did not create a group for the elements in question.
The next change to the rules is to widen where the four existing kinds are instantiated, and to measure the added groups per
database against the flag-rate estimate (rule groups fire on 0.02% to 0.7% of clear pairs).

## An LLM at query time, with and without our groups (2026-12-05, `llm_inventory.py`, Sonnet through subagents, about 180k tokens)

Written BIRD questions (88 ambiguous, 44 clear), one job per database.
                                   recall   false alarms   F1      recall E / O / X
  encoder G10 (no LLM online)      55/88       5/44       0.743    24/40  16/30  15/18
  LLM, schema + question           63/88       0/44       0.834    30/40  15/30  18/18
  LLM, schema + question + groups  65/88       1/44       0.844    31/40  17/30  17/18
The LLM at query time is ahead by 9 points of F1; giving it our groups adds 2 questions.  Caveats: the questions were written by
an LLM of the same family, which favours the LLM baselines; the questions of a database were judged together in one context;
no natural (BIRD dev) questions in this comparison.  Operation is the weakest kind for all three (15 to 17 of 30).

## 2026-12-05  Larger backbones and the scope label fix (is capacity or labels the limit?)

Same data and recipe as G10 (`READ_EXTRA=.cache/trigpairs_bal5.json READ_EXTRA_X=1 python joint.py train 10`), only the backbone changes
(`JOINT_MODEL`, `JOINT_LR=1e-5`; DeBERTa-v3-large needs `JOINT_BS_ROLE=24 JOINT_BS_READ=16` on a 24GB GPU).  One block per checkpoint:
`JOINT_TAG=<tag> [JOINT_MODEL=..] PYTHONUTF8=1 python tag_report.py score`, then `python tag_report.py`.

                                    G10 deberta-v3-base   DL10 deberta-v3-large   BG10 bge-reranker-v2-m3   SC10 = G10 + scope pairs
    parameters / training time      184M / 80 min         434M / 2h55m            568M / 1h40m              184M / +5 min
    AMBROSIA few-shot F1            0.745                 0.733                   0.685                     0.757
    AMBROSIA test F1                0.655                 0.654                   0.606                     0.682
       attachment F1                0.841                 0.817                   0.825                     0.841
       scope P / R                  0.867 / 0.464         0.792 / 0.449           0.762 / 0.327             0.882 / 0.580
       vague F1                     0.563                 0.606                   0.560                     0.560
    AmbiQT dev / heldout / tables   0.564 / 0.598 / 0.849 0.528 / 0.605 / 0.851   0.592 / 0.600 / 0.813     0.557 / 0.592 / 0.844
    BIRD dev flagged                27.3%                 25.0%                   31.7%                     24.0%
    BIRD written recall / FA        55/88, 5/44           51/88, 7/44             57/88, 7/44               54/88, 5/44

Capacity is not the limit: 2.4x and 3x larger backbones on the same labels give the same numbers (single seed each; differences of a
few points are within run-to-run variation).  Labels are: SC10 continues G10 for 1,500 steps with 4 of 32 read rows taken from
`.cache/scope2_pairs.json` (675 pairs, embedded each/every/all labelled open, explicit forms labelled named; `python hard_pilot.py SC 4 1500
scope2_pairs.json`) and moves scope recall 0.464 -> 0.580 with no loss elsewhere; AMBROSIA test F1 0.682 against 0.675 of PRECISE-LLM.
Not run: a control that continues G10 for the same steps without the scope pairs, so the drop of BIRD flags 27.3% -> 24.0% is not attributed.
Checkpoints kept: joint_DL10.pt (1.7G), joint_BG10.pt (2.3G), joint_SC10.pt (0.7G).

## 2026-12-05 (later)  Label fixes by continued training from G10: control, scope, gap rule kinds, teacher pilot

All rows: G10 continued for 1,500 steps (`hard_pilot.py <tag> <rows per batch of 32> 1500 <files>`, 5 min), then `tag_report.py`.
Extra data, all written by Claude Sonnet 5.5 on Spider training databases through `trigger_data.py` (no AMBROSIA / BIRD database):
  scope2_pairs.json   675 pairs, 40 databases (task trigdata_scope2): embedded each / every / all open, explicit forms named
  scope3 -> scope23_pairs.json   +621 pairs, 45 other databases (trigdata_scope3): more forms (attributes of the linked thing,
                      relative clause, quantifier last, parenthesis).  The list of forms was written after reading the misses on the
                      AMBROSIA few-shot split (our dev split); the wording of this batch is therefore closer to AMBROSIA.
  gaps1_pairs.json    582 pairs, 40 databases (trigdata_gaps1, `TRIG_GAPS=1` groups: rows or distinct of an own column, pooled or
                      per group average, latest or all rows); gaps1_none.json 1,384 rows: natural and plain questions of the same
                      database with these groups, label none.

                              G10     W10 control   SC10 scope2   SD10 scope2+3   SG10 +gaps1   SH10 +gaps1 +none
    rows per batch            -       0             4             4               6             8
    AMBROSIA few-shot F1      0.745   0.714         0.757         0.824           0.806         0.801
    AMBROSIA test F1          0.655   0.638         0.682         0.745           0.741         0.750
       scope P / R            .867/.464 .859/.380   .882/.580     .882/.913       .877/.931     .879/.922
       attachment F1          0.841   0.839         0.841         0.841           0.857         0.850
       vague F1 (FA)          0.563 (.308) 0.575 (.278) 0.560 (.297) 0.545 (.328) 0.531 (.378)  0.548 (.326)
    AmbiQT dev/heldout/tables .564/.598/.849 .555/.622/.851 .557/.592/.844 .568/.592/.839 .525/.580/.823 .540/.563/.827
    BIRD dev flagged          27.3%   23.9%         24.0%         25.7%           30.2%         25.8%
    BIRD written recall / FA  55/88, 5/44  54/88, 6/44  54/88, 5/44  54/88, 5/44   60/88, 8/44   56/88, 6/44

- Control: continuing without new rows lowers BIRD flags by 3.4 points and scope recall to 0.380; the scope gain is from the pairs
  (0.380 -> 0.913), the drop of BIRD flags is from the extra steps.  PRECISE-LLM: scope recall 0.918, test F1 0.675.
- Gap rules end to end (`gaps_e2e.py`, 84 added rule groups on BIRD, 78 active), stored rules -> stored + gap rules:
    G10   27.3% / 55 / 5  ->  27.4% / 57 / 5      (the model has no training question for the new kinds: they almost never fire)
    SG10  30.2% / 60 / 8  ->  43.7% / 78 / 21     (open and named questions only: latest-or-all fires on 260 dev questions)
    SH10  25.8% / 56 / 6  ->  30.1% / 66 / 9      (with none rows); without latest-or-all: 27.3% / 62 / 6
  SH10 with rows-or-distinct and pooled-or-per-group: same BIRD flag rate as G10, written recall 55 -> 62 of 88, F1 on the written
  questions 0.743 -> 0.795 (Claude Sonnet 5.5 at query time: 0.834).  Latest-or-all costs 2.8 points of flags for 4 questions; it was
  also the weakest gap kind in the validity check (53%).  A new group kind needs open, named AND none questions.
- Teacher pilot (`distill.py`, Claude Opus 5.5, 282 pairs on 20 training databases, sampled by the score of SC10):
    model fires 75: none 43%, named 55%, open 3% | near 87: 33 / 67 / 0 | far 120: 92 / 8 / 0
  The teacher finds no missed open pair and calls 97% of the fires on natural questions not open.  On training databases the model
  fires on 6% of questions (24% on BIRD), so the informative pairs are on databases the model has not seen.
- These are pilots by continued training.  Not done: one training run from scratch with the merged data; seeds.

## 2026-12-06  The ambiguity score, its components, its consistency under edits, and reasoning over the intent graph

Goal stated by the user: the system returns an ambiguity score and an explanation (which decisions are open and how much each
contributes); the score must be shown to be accurate and consistent under programmatic edits; reasoning over the ontology should
do what similarity cannot.  Checkpoint SH10 throughout (a pilot checkpoint, one seed).  GPU: about 25 minutes of inference on GPU 5.

### Score and components (`ambiguity_score.py`, cached features)
One value p per exclusive group (word group: min(open, strength); rule group: P(open)).  Components = groups with p >= 0.1, share =
p / sum.  Question score: max (what the 0.5 rule thresholds), or 1 - prod(1 - p), or sum.
`JOINT_TAG=SH python ambiguity_score.py accuracy | pairs | show "BIRD written" 6`

                     n    amb   max: AUROC  Brier  ECE    or: AUROC  Brier  ECE
  AMBROSIA test    3819  1149       0.891  0.153  0.130      0.880  0.167  0.167
     attachment     978   326       0.942  0.091  0.091      0.940
     scope         1350   450       0.966  0.064  0.064      0.959
     vague         1491   373       0.703  0.275  0.231      0.707
  ambiqt-heldout   1534   224       0.890  0.114  0.099      0.866
  ambiqt-tables    2024   886       0.911  0.122  0.078      0.905
  BIRD written      132    88       0.810  0.218  0.217      0.791  0.188  0.139
Reliability of max on AMBROSIA test (share ambiguous per score bin): [0,.2) 5% of 2,049; [.2,.4) 17%; [.4,.6) 32%; [.6,.8) 68%;
[.8,1] 69% of 1,261.  The score ranks well and is too high at the top: it is not yet a calibrated probability.  max is at least as
good as the noisy-or on every set except BIRD written (Brier), so max stays the question score.

### Consistency 1: the benchmark's own rewrites (`ambiguity_score.py pairs`)
AMBROSIA test, 2,670 pairs (ambiguous question, one of its clear rewrites): the ambiguous one scores higher in 86.2% (mean drop 0.605);
attachment 94.8%, scope 97.3%, vague 72.2%.  Above all of its rewrites: 81.0% of 1,149 questions (vague 56.3%).

### Consistency 2: programmatic edits (`score_edits.py`, BIRD written questions, 447 texts made by string operations)
clarify: q + " Here I mean: <reading>."   ladder: three questions of one database in one request, k of them without the clarification.
`TRIG_GAPS=1 JOINT_TAG=SH python score_edits.py run 2` then `report`.
- clarify, 183 pairs: score lower in 65.6%, higher in 29.5%, mean drop 0.136.  Questions detected alone (130 pairs): lower 76.2%,
  mean drop 0.213.  Flagged: 70.5% alone, 53.6% clarified.
- per decision (130 pairs): the decision that made the question ambiguous falls in 82% (mean p 0.91 -> 0.56) and is settled (< 0.5)
  in 42%.  In 52% of the pairs another decision was already above 0.5, and in 9% one crosses 0.5 only because of the added words.
- ladder (22 triples, 8 subsets each): mean max score k=0..3: 0.586, 0.620, 0.652, 0.707; flagged 50 / 55 / 62 / 68%.
  One more part opened: score up 60%, same 3%, down 37% (264 steps).  The sum of p falls with k (2.97 -> 2.55).
Reading: the direction is right on average and the effect is small.  The score is not consistent under a stated reading: the model
was trained on fluent "named" questions, not on a reading stated after the question, and half of the time the question level is held
up by a second decision.  This is the weakest result of the day and the next thing to fix (training rows: open question + stated
reading -> named, built by the same string operation on the training databases).

### Reasoning over the intent graph (`onto_reason.py`; symbolic steps on top of the encoder's scores, no LLM)
link: a column is linked by its name or by a stored value in the question, a table by its name.  region: linked tables plus the
tables on key paths between them.
`JOINT_TAG=SH python onto_reason.py rules | region | binding | duplicates`

  step                         BIRD dev flagged   written recall   written FA
  encoder only                       25.8%            56/88           6/44
  named (a word group whose members are partly named is settled)   23.1%   55/88   6/44
  named + hint (the same test on BIRD's hint text)                 21.3%   55/88   6/44
  region (a decision counts only inside the region)                22.9%   53/88   6/44
  named + hint + region                                            19.0%   52/88   6/44
  upper bound for region (tables of the gold SQL, dev only)        22.0%
G10 gives the same picture (27.3 -> 23.4 -> 21.3%).  "named" costs one detection for 2.7 points of flags; "region" costs three and
its upper bound shows it cannot do more: most false alarms are inside the tables the question is about.

binding (one construction in the question is one decision; rule groups of one sub-tree of the taxonomy that fire together are
alternatives, keep the ones whose elements are linked best, a stored value counting double).  AMBROSIA test, flagged ambiguous
questions, a listed decision is right when its columns occur in the gold queries:
  attachment (288)   decisions listed 3.19 -> 2.11, all listed right 44% -> 68%, first right 86% -> 87%, some right 96% -> 92%
  scope (415)        1.06 -> 1.05, all right 100%
duplicates (decisions that share two probe queries are merged): almost no effect (AMBROSIA 1.57 -> 1.56 open decisions per
ambiguous question, ambiqt-tables 1.93 -> 1.78).  The repeated decisions are not duplicates by result; they are the same
construction bound to the wrong elements, which the binding step handles.

### Taxonomy grid (proposal, not yet checked against data)
Rows: part of the query (source and join, row filter, grouping, aggregate, output and order).  Columns: E which thing, O how to
combine, X where the line is.  The 24 BIRD written questions without a group: 3 have a group the matcher refused (cut-off readings
worded as threshold / top few), 11 need an existing kind instantiated more widely, 4 need join paths on keys confirmed by data,
6 need a new kind (which values of a category column a word covers).

### Same questions as the LLM baselines, SH10 added (2026-12-06, `baseline_llm2.py` with `OURS` pointed at the SH10 caches)
F1 (question-level).  LLM runs are the ones of 2026-11-27 / 11-30 (zero-shot; "opus_sep" = one context per part).
                              Sonnet 5.5   Opus 5.5   Opus 5.5 sep   G10    SH10
  AMBROSIA scope (279)           35.1        88.0        71.7        56.9   90.8
  AMBROSIA attachment (150)      62.9        97.1        93.5        87.4   88.2
  AMBROSIA both (429)            46.9        91.4        80.5        70.0   89.9
  AmbiQT heldout (150)           83.6        87.9         -          64.4   59.0
  AmbiQT tables (150)            87.1        97.0         -          81.5   78.8
  AmbiQT both (300)              85.9        94.0         -          76.2   72.5
BIRD written: Sonnet 5.5 0.834, G10 0.743, SH10 with two gap rule kinds 0.795.  No LLM run on AMBROSIA vague or on the full sets.

### Symbolic steps on every set: not adopted as defaults (`onto_reason.py allsets`, SH10, F1 / clear questions flagged)
                     encoder only     named            ends             named + ends
  AMBROSIA test      0.750 / 0.182    0.748 / 0.173    0.750 / 0.181    0.748 / 0.172
  ambiqt-heldout     0.563 / 0.121    0.475 / 0.096    0.573 / 0.112    0.484 / 0.087
  ambiqt-tables      0.827 / 0.141    0.830 / 0.136    0.831 / 0.132    0.834 / 0.127
  ambiqt-dev         0.540 / 0.186    0.547 / 0.120    0.545 / 0.179    0.553 / 0.112
  BIRD written       0.747 / 0.136    0.738 / 0.136    0.731 / 0.091    0.722 / 0.091
"named" (a word group is settled when some of its members are named) lowers the BIRD dev flag rate by 2.7 points but takes
AmbiQT held-out recall from 0.670 to 0.487: there the question's own word is the name of one of the injected synonym columns and
the question is still labelled ambiguous.  "ends" (rows-or-distinct across A - B needs both tables linked) moves every set by
less than a point.  Neither is a safe default; the binding step (explanation only, flags unchanged) is the one that holds.

### Why AmbiQT fell from G10 to SH10 (cached features, question by question)
New false alarms come from rule groups "A - B" (rows or distinct across a relation): held-out 37, tables 42, dev 28 clear
questions flagged only by SH10 through a rule group ("How many continents are there?" -> countries - continents).  Lost
detections are word groups that slipped below 0.5 (held-out 11, tables 19, dev 10).  Both arrive with the gaps1 rows
(SD10 without them: 0.568 / 0.592 / 0.839).  Some of the "false alarms" are real ambiguity that AmbiQT does not label
("average age of the dogs who have gone through any treatments").

### Rows by string operations and reference SQL (`edit_rows.py`), pilot SJ10
clar1_pairs.json: 4,720 rows; an open training question followed by a reading of its group in one of four wordings -> named
(3,126), followed by a reading of another kind of group -> still open (1,594).  The wording "Here I mean:" is not used (test only).
ends_none.json: 2,608 rows; a Spider training question whose reference SQL does not use both tables of an "A - B" rule group -> none.
SJ10 = G10 + 1,500 steps with 12 extra rows per batch (scope23, gaps1, gaps1_none, clar1, ends_none).

### Pilot SJ10: result (2026-12-06) — not adopted

Continued from G10 with `scope23_pairs, gaps1_pairs, gaps1_none, clar1_pairs, ends_none` (1,500 steps, single seed).

| | SH10 | SJ10 |
|---|---|---|
| AMBROSIA test F1 / false-alarm rate | 0.750 / 0.182 | 0.718 / 0.249 |
| attachment F1 | 0.850 | 0.813 |
| scope F1 | 0.900 | 0.873 |
| vague F1 | 0.548 | 0.520 |
| ambiqt-dev / heldout / tables F1 | 0.540 / 0.563 / 0.827 | 0.554 / 0.595 / 0.831 |
| BIRD dev flagged, written recall, written false alarms | 25.8%, 56/88, 6/44 | 31.8%, 53/88, 8/44 |
| clarify: score lower / higher, mean drop | 65.6% / 29.5%, 0.136 | 59.0% / 38.3%, 0.072 |
| clarify: flagged alone -> clarified | 70.5% -> 53.6% | 69.3% -> 61.2% |
| ladder k=0..3 (max) | 0.586 0.620 0.652 0.707 | 0.798 0.814 0.822 0.825 |

Diagnosis (detected questions, the decision with the largest p when the question stands alone):

| | SH10 | SJ10 |
|---|---|---|
| that decision: p alone -> clarified | 0.91 -> 0.56 | 0.89 -> 0.50 |
| that decision below 0.5 after the statement | 42% | 47% |
| best other decision: p alone -> clarified | 0.56 -> 0.51 | 0.52 -> 0.57 |
| other decisions newly at 0.5 or more | 12 | 27 (14 of them rule groups of kind O) |

The stated reading does settle its own decision a little more often, but the added sentence now opens unrelated rule groups
("How many schools are there in Fresno? Here I mean: schools located in Fresno County" raises "schools - schools.edopsname"
from 0.10 to 0.97). `clar1_pairs` had "open question + reading of another group -> open" and nothing for the other two labels,
so "question + added statement" became a cue for open. `edit_rows.py clar2` adds the missing half: a stated reading of another
group of the same database (taken from the groups paired with the same training question) leaves the label unchanged, for
none, named and open rows alike (8,500 rows: 3,000 own reading -> named; 3,000 none, 1,500 open, 1,000 named unchanged).
Pilots SL10 (`clar2_pairs` + `ends_none`) and SK10 (`ends_none` only, to attribute the AmbiQT gain and the AMBROSIA loss).

### Default explanation with binding; taxonomy grid filled from the BIRD space (2026-12-06)

`onto_reason.explain(f)` is the default explanation: decisions with p >= 0.10 after the binding step (rule groups of one
family folded into the best-linked one, which then "stands for" the others). Score and flag are unchanged.
`JOINT_TAG=<tag> python onto_reason.py show "<set>" [n]` prints worked examples (e.g. "Show me all central banks and
commercial banks in the UK.": 4 listed decisions -> 1, "kinds of banks by types_of_bank", stands for 3 more).

Exclusive groups of the 11 BIRD dev databases by grid cell (part of the query x kind), with the probe outcome:

| part of query | E which thing | O how to combine | X where the line is |
|---|---|---|---|
| source / join | 4 join paths (3 differ) | none | none |
| row filter | none | 198 (178 differ, 6 one empty, 14 unchecked) | 377 (362 differ) |
| grouping | none | 15 (7 differ, 6 one empty) | none |
| aggregate | none | 179 (159 differ) | none |
| output / order | none | none | none |
| any part | 37 same-name columns + 191 word groups (225 differ) | | |

Seven of the fifteen cells have no group at all. The cells the 24 uncovered written questions pointed at (row filter x E:
value subset of a category column; output x X: top one or top few; source x O: rows without a match) are among the empty ones,
so the grid does predict where the space is thin. Placing the written questions by part of query needs a label per question
(only E / O / X is recorded now) and is not done.

### Pilots SK10 and SL10: result (2026-12-06)

Both continued from G10, 1,500 steps, single seed. SK10 = SH10 rows + `ends_none`. SL10 = SK10 rows + `clar2_pairs`.

| | G10 | SH10 | SK10 | SL10 |
|---|---|---|---|---|
| AMBROSIA test F1 / false-alarm rate | – | 0.750 / 0.182 | 0.744 / 0.196 | 0.727 / 0.215 |
| attachment / scope / vague F1 | – | 0.850 / 0.900 / 0.548 | 0.863 / 0.889 / 0.539 | 0.829 / 0.889 / 0.519 |
| AMBROSIA few-shot split F1 | – | 0.801 | 0.812 | 0.790 |
| ambiqt-dev / heldout / tables F1 | – | 0.540 / 0.563 / 0.827 | 0.572 / 0.599 / 0.849 | 0.554 / 0.570 / 0.845 |
| BIRD dev flagged, written recall, false alarms | – | 25.8%, 56/88, 6/44 | 27.2%, 54/88, 6/44 | 28.6%, 54/88, 5/44 |
| LLM-baseline subsets: AMBROSIA scope+attachment 429, F1 | 70.0 | 89.9 | 90.0 | – |
| LLM-baseline subsets: AmbiQT 300 (heldout 150 / tables 150), F1 | 76.2 (64.4 / 81.5) | 72.5 (59.0 / 78.8) | 77.8 (70.6 / 81.5) | – |
| clarify: lower / higher, mean drop | – | 65.6% / 29.5%, 0.136 | not run | 62.3% / 33.9%, 0.130 |
| ladder k=0..3 (max); steps up | – | 0.586 0.620 0.652 0.707; 60% | not run | 0.577 0.649 0.702 0.743; 64% |

SK10 score accuracy (AUROC): AMBROSIA test 0.890, ambiqt-heldout 0.911 (SH10 0.890), ambiqt-tables 0.927 (0.911), BIRD written 0.791 (0.810).
AMBROSIA rewrites ordered 86.7%.

Decisions:
- `ends_none` (reference SQL does not touch both tables of an "A - B" rule group -> none): **kept**. It removes the AmbiQT
  regression (above G10 on the same 300 questions) at 0.6 points of AMBROSIA F1 and two written BIRD detections.
- `clar1_pairs` / `clar2_pairs` (stated reading -> named): **not kept**. clar2 removes the side effect of clar1, but the
  consistency numbers only return to the SH10 level (ladder slightly better, clarify not) and AMBROSIA loses 1.7 points.
  String-appended statements in training do not fix the consistency of the question score.
- Why the question score moves little when one reading is stated: the stated decision does fall (82% of pairs, p 0.91 -> 0.56),
  but (1) 52% of the detected questions have a second decision at 0.5 or more, so the max does not move, and (2) the written
  readings are free text ("schools located in Fresno County"), not the reading strings of a group.

### Consistency at two levels, free text against group text (`score_edits.py own`, `levels`; 2026-12-06)

BIRD written questions that are detected. One reading is stated after the question ("... Here I mean: <reading>.").
free text = the annotator's reading of the question; group text = a reading of the question's top decision in the words of the group.

| checkpoint | statement | pairs | stated decision p | falls | below 0.5 | other decisions newly >= 0.5 | question score lower | mean drop | still flagged |
|---|---|---|---|---|---|---|---|---|---|
| SH10 | free text | 130 | 0.91 -> 0.56 | 82% | 42% | 9% | 76% | 0.213 | 68% |
| SH10 | group text | 135 | 0.90 -> 0.41 | 96% | 61% | 7% | 90% | 0.273 | 58% |
| SK10 | free text | 126 | 0.91 -> 0.53 | 81% | 42% | 6% | 78% | 0.209 | 70% |
| SK10 | group text | 132 | 0.89 -> 0.40 | 89% | 61% | 8% | 85% | 0.268 | 62% |
| SL10 (trained with `clar2_pairs`) | free text | 124 | 0.91 -> 0.47 | 85% | 52% | 18% | 76% | 0.247 | 65% |
| SL10 | group text | 127 | 0.90 -> 0.05 | 99% | 97% | 14% | 91% | 0.406 | 43% |

Reading: (1) at the level of the stated decision the score is consistent in direction (falls in 81-99% of pairs); (2) when the
statement uses the group's own words, a model trained on such rows settles the decision almost always (97%), so the mechanism
works; (3) it transfers weakly to free-text statements (52%), which is the open problem: a free-text reading has to be mapped
to a reading of the group; (4) the question score (max) stays flagged in 43-70% because a second decision is open.
SK10 full edit report: clarify lower 67.8% / higher 27.9%; ladder 0.655 0.658 0.690 0.713, steps up 60%.
SK10 with the two gap rule kinds on BIRD: flagged 30.8%, written recall 62/88, false alarms 10/44 (stored rules: 27.2%, 54/88, 6/44).

### Score calibration (`ambiguity_score.py calibrate`, SK10, 2026-12-06)

A monotone step map (isotonic regression) fitted on the dev sets (ambrosia-dev + ambiqt-dev, 1,601 questions, 343 ambiguous),
measured on the test sets. Ranking and the 0.5 rule on the raw score are unchanged. A raw score of 1.00 maps to 0.73, 0.75 to 0.44.

| | raw Brier / ECE | calibrated Brier / ECE |
|---|---|---|
| AMBROSIA test | 0.159 / 0.138 | 0.126 / 0.048 |
| attachment | 0.089 / 0.087 | 0.086 / 0.080 |
| scope | 0.069 / 0.068 | 0.071 / 0.077 |
| vague | 0.286 / 0.243 | 0.201 / 0.154 |
| ambiqt-heldout | 0.102 / 0.103 | 0.081 / 0.027 |
| ambiqt-tables | 0.107 / 0.063 | 0.124 / 0.105 |
| BIRD written | 0.218 / 0.204 | 0.278 / 0.297 |

It helps where the share of ambiguous questions is close to the dev sets (21%: AMBROSIA 30%, ambiqt-heldout 15%) and hurts where
it is far (ambiqt-tables 44%, BIRD written 67%). A calibrated probability needs the base rate of the question population; the
raw score is kept as the default and the map is an option (`.cache/score_calibration_<TAG>.json`).

### Two rule kinds for empty grid cells (`triggers.grid_triggers`, `TRIG_GAPS=2`), pilot SM10 (2026-12-06) — rules not adopted

Rules: "all or one kind of T by C" (row filter x E: a text column with 2-8 distinct values; every row, or the rows of one kind)
and "top one or top few" (output x X; one group per database, cue: a superlative word). Training questions: task
`trigdata_grid1`, 40 Spider training databases, 116 places, written by Claude Sonnet 5.5 (about 227k tokens) ->
`grid1_pairs.json` 696 rows; `grid1_none.json` 2,344 rows (plain questions, questions of the other kind of place, and real
Spider questions labelled by their reference SQL; `edit_rows.py grid`). SM10 = SK10 rows + these, 1,500 steps from G10.

| | SK10 | SM10 |
|---|---|---|
| AMBROSIA test F1 / few-shot split F1 | 0.744 / 0.812 | 0.750 / 0.804 |
| ambiqt-dev / heldout / tables F1 | 0.572 / 0.599 / 0.849 | 0.550 / 0.606 / 0.840 |
| BIRD, stored rules: flagged, written recall, false alarms | 27.2%, 54/88, 6/44 | 26.2%, 56/88, 4/44 |
| + gap rules of 2026-12-02 | 30.8%, 62/88, 10/44 | 30.1%, 64/88, 8/44 (written F1 0.800) |
| + "all or one kind" | – | 35.9%, 74/88, 13/44 (written F1 0.846) |
| + "top one or top few" | – | no change (fires on 6 dev questions) |

"all or one kind" adds 10 written detections and 5 false alarms, and fires on 159 BIRD dev questions. Of the 12 ambiguous
questions it flags that nothing else flags, the flagged column is among the gold elements in 4 and is an unrelated column in 8
("How many red cards are there?" flagged through `cards by rarity`). The gain in recall is mostly a coincidence of flagging
any question about a table that has a category column, so the rule is **not adopted**. What these questions need is a group
over the values of one column that a question word can mean ("withdrawn": VYDAJ or VYBER), which needs word knowledge about
stored values, not a schema rule. "top one or top few" is harmless and gives nothing on BIRD: **not adopted** either.
SM10 with the stored rules is on the level of SK10 (single seeds; the differences are within run-to-run variation).

## A stated reading read on its own (`score_edits.py settle`, 2026-12-06) — no new training

The clarification is not appended to the question. The statement is read by the same read head against each decision the
question leaves open, and `p(decision | question, statement) = p(decision | question) * (1 - P(named | statement, decision))`.
SK10, detected BIRD written questions, decisions with p >= 0.1 (`TRIG_GAPS=1`, CPU, 2,672 pairs):

| statement | n | P(named) on the top decision | top decision p | below 0.5 | question score | still flagged |
|---|---|---|---|---|---|---|
| annotator's reading (free text) | 126 | 0.47 | 0.91 -> 0.47 | 47% | 0.91 -> 0.64 | 62% |
| a reading of the top decision, group wording | 132 | 0.83 | 0.89 -> 0.16 | 84% | 0.89 -> 0.45 | 33% |
| control: reading of another question, same database | 120 | 0.04 | 0.90 -> 0.87 | 5% | 0.90 -> 0.88 | 98% |
| control: reading of another open decision, same question | 200 | 0.25 | 0.92 -> 0.69 | 26% | 0.92 -> 0.80 | 82% |

Against appending the statement (same checkpoint): group wording 61% -> 84% settled without the `clar2` rows (which cost 1.7
points on AMBROSIA); free text 42% -> 47%. The control with an unrelated statement settles 5%. Free text stays the open
problem: in about half of the pairs the annotator's sentence is not read as naming a reading of the top decision (it may be
about another decision; no label says which).

## Groups over the stored values of a column (`value_groups.py`, pilot 2026-12-06) — not continued

Offline step: per database, Claude Sonnet 5.5 gets the category columns (text, 2-30 distinct short values, not key / id /
name / date; at most 14) with their values and row counts and proposes words that fit two or more different value sets.
Data check: every value exists, readings are different sets. 9 jobs (2 BIRD dev databases have no such column), about 83k
subagent tokens, 31 groups proposed, 31 pass (`.cache/value_groups.json`).

- Target was the written ambiguous questions SK10 misses (28 with gap rules). Only 4 of them are about values of one column,
  and the groups reach none: "withdrawn" is proposed as "withdrawal" (word form), `status.status` has more than 30 values,
  "members" (all or not inactive) and `rtype` were not proposed.
- The words occur in 4 other written ambiguous questions (3 on the gold column, all already detected) and 2 clear ones, and in
  139 of 1,534 BIRD dev questions (88 from one loose word form, "normal").
- Read head without training on this kind of group: of 4 ambiguous questions 1 open ("fast"), 1 named ("rare", which is also a
  stored value), 2 none; of 2 clear ones 1 open. Using the groups would need training questions and a training run.
- The 28 misses by cause: 10 have the right word group but the read head says named or none (2 of them are held back by a low
  strength); 4 values of one column; about 10 operations with no rule (rows or distinct things 3, stored or computed value 3,
  any or latest record, at least one or every, pooled or per group); 3 cross-table columns without a group; 3 extent.
- Splitting a large word group into a two-member part does not change the read head's answer (3 questions tried:
  "street address", "in Fresno", "live in New York" stay "named").
- Signal tried: a value quoted in the question is stored in two or more member columns of one word group ("Fresno" in
  `schools.city` and `schools.county`). Written questions: 19 ambiguous and 0 clear have it, but only 5 of the 28 misses, and in
  2 of those it is the gold group (Fresno, New York). It holds for 282 of 1,534 BIRD dev questions (a name stored in several
  tables, forename / surname). Too broad to be a rule on its own; **not adopted**.

## LLM baselines completed; checkpoints removed; from-scratch run T10 started (2026-12-06)

Rule from the user: large-model baselines are in every final comparison (name the model), one seed per training run.
New runs through subagents, zero-shot, prompt of `baseline_llm.py`: AMBROSIA vague, 372 questions (93 ambiguous) of 50 random
test databases (`baseline_llm2.py` tag `ambv`), with Claude Sonnet 5.5 and Claude Opus 5.5, in one context and in the
separated protocol (`_sep`: a question and its rewrites go to different contexts); written BIRD questions with Claude Opus 5.5
(task `llm_noinv_opus`, the prompts of `llm_noinv`). About 0.76M subagent tokens on Sonnet and 0.84M on Opus.

F1, question level; ours = SK10 (one seed, continued from G10), fixed rule 0.5:

| set | n | PRECISE-LLM (paper) | Sonnet 5.5 | Opus 5.5 | ours |
|---|---|---|---|---|---|
| AMBROSIA scope + attachment, separated | 429 | – | 46.9 | 80.5 | 90.0 |
| AMBROSIA vague, separated | 372 | – | 75.3 (P 63 R 94) | 94.2 (P 93 R 96) | 56.1 (P 42 R 86) |
| AMBROSIA three types, separated | 801 | – | 58.5 | 86.2 | 73.2 |
| AMBROSIA test, full | 3,819 | 67.5 | – | – | 74.4 |
| AmbiQT heldout + tables | 300 | – | 85.9 | 94.0 | 77.8 |
| BIRD written (with gap rules) | 132 | – | 83.4 (63/88, 0/44) | 86.5 (67/88, 0/44) | 77.5 (62/88, 10/44) |

One context instead of separated: Opus 91.4 on scope + attachment, vague Sonnet 83.2 / Opus 94.1. Earlier tables that put
"Opus 91.4" next to "Sonnet 46.9" mixed the two protocols; the separated numbers are the comparable ones.
Not run: an LLM on the full 3,819 questions; PRECISE-LLM on the samples (code on request only).

Checkpoints deleted from `.cache` (44 files, about 30GB): all `joint_*` pilots except `joint_G10.pt` (base) and
`joint_SK10.pt` (reported), and all `group_read_*` of the three-model pipeline. Feature caches of the deleted tags are kept,
so their tables can still be printed. `checkpoints/` (hard links, SHA256SUMS) untouched.

T10: one run from scratch, `JOINT_TAG=T READ_EXTRA=.cache/trigpairs_sk.json READ_EXTRA_X=1 python joint.py train 10`
(`trigpairs_sk.json` = trigpairs_bal5 + scope23_pairs + gaps1_pairs + gaps1_none + ends_none, 64,158 rows), seed 10, GPU 6.

## T10: one run from the public base model; delivered checkpoint (2026-12-06)

`JOINT_TAG=T READ_EXTRA=.cache/trigpairs_sk.json READ_EXTRA_X=1 python joint.py train 10` (27,213 steps, one GPU), then
`TRIG_GAPS=0 python tag_report.py score`, `TRIG_GAPS=1 python gaps_e2e.py feats`, `TRIG_GAPS=1 python score_edits.py run` and
`settle`. Checkpoint `checkpoints/joint_T10.pt` (SHA256SUMS). SK10 = the two-stage run (G10, then continued on the added rows).

| F1 unless noted | SK10 | T10 |
|---|---|---|
| AMBROSIA few-shot | 81.2 | 82.7 |
| AMBROSIA test, full (3,819) | 74.4 (P 65.5 R 86.2) | 74.1 (P 68.5 R 80.7) |
| attachment / scope / vague | 86.3 / 88.9 / 53.9 | 78.5 / 88.9 / 57.7 |
| ambiqt-dev / heldout / tables | 57.2 / 59.9 / 84.9 | 58.8 / 66.3 / 86.6 |
| BIRD written, stored rules | 54/88, 6/44 | 59/88, 7/44 |
| BIRD written, with gap rules | 62/88, 10/44 (77.5) | 66/88, 10/44 (80.5) |
| BIRD dev flagged, with gap rules | 30.8% | 30.6% |
| samples of the LLM table: scope+att 429 / vague 372 / three 801 / AmbiQT 300 | 90.0 / 56.1 / 73.2 / 77.8 | 85.3 / 58.1 / 72.3 / 78.2 |
| AUROC AMBROSIA / heldout / tables / BIRD written | 0.890 / 0.911 / 0.927 / 0.791 | 0.877 / 0.924 / 0.929 / 0.786 |
| ECE raw, AMBROSIA / BIRD written | 0.138 / 0.204 | 0.130 / 0.182 |
| rewrites ordered (AMBROSIA pairs) | 86.7% | 86.7% |
| ladder k=0..3 (max); steps up | 0.655 0.658 0.690 0.713; 60% | 0.471 0.510 0.577 0.666; 53% |
| settle, below 0.5: group text / free text / other question / other decision | 84% / 47% / 5% / 26% | 85% / 43% / 7% / 29% |

Level overall, so T10 is the delivered checkpoint (one run, no dependence on G10). Lower in T10: attachment (-7.8 F1, recall
89.6 -> 79.4) and the share of ladder steps that go up. Higher: vague precision, AmbiQT held-out, BIRD written recall.
The cause of the attachment drop is not known. One seed each, so differences of a few points are not established.
Against the LLM baselines (separated protocol) with T10: scope + attachment 85.3 vs Opus 80.5 / Sonnet 46.9; vague 58.1 vs
94.2 / 75.3; three types 72.3 vs 86.2 / 58.5; AmbiQT 78.2 vs 94.0 / 85.9; BIRD written 80.5 vs 86.5 / 83.4.

## Bounded equivalence check of the probe queries (`group_equiv.py`, 2026-12-08) — a second layer, not a filter

Question: when two readings of a group give the same result on the current data, are they the same query, or only the same
on this data?  Tool: VeriEQL as shipped with SpotIt+ (https://github.com/ai-ar-research/SpotIt-plus, modified BSD;
papers https://arxiv.org/abs/2510.26840 and https://arxiv.org/abs/2603.04334).  It searches for a database with at most
k rows per table on which two queries differ.  No LLM, no GPU; the mined constraints of SpotIt+ (which use an LLM) are not used.

Setup (downloaded code in its own directory and environment, not in the repository):
`git clone https://github.com/ai-ar-research/SpotIt-plus data/spotit_dl/repo; git submodule update --init verieql`;
`python -m venv data/spotit_dl/venv`; `pip install z3-solver==4.15.0 mo-sql-parsing==8.205.22260 ujson ordered_set lark tqdm
pandas==2.3.3 pyyaml prettytable func_timeout`; copy `verieql/z3py_libs/*.py` into the environment's `z3/` package.
Run: `python group_equiv.py run` (1,955 probe pairs of the 917 BIRD groups, 8 processes, about 9 minutes), `report`.

Two things had to be changed to get correct answers:
- the tool's own BIRD schema file lists a two-column primary key as two one-column keys, which made 15 pairs "equivalent"
  that the real data separates.  `group_equiv.schema` now reads tables, types and keys from the SQLite file (any database).
- 2 rows per table are too few (26 of 49 "equivalent" verdicts turned into counterexamples at 3 rows); default is 3.

Result at 3 rows per table, groups by (structure, current data):

| | groups |
|---|---|
| checked | 497 of 917 (54%) |
| different by structure, different on the data | 475 |
| different by structure, same on the data (ambiguous by structure, not visible in this data) | 13 |
| same by structure, same on the data (not a decision; already dropped by the data test) | 5 |
| same by structure, "different" on the data | 2 |
| not checked | 420 (46%) |

- The 2 contradictions are a flaw of our data test, not of the checker: `GROUP BY <primary key> ORDER BY SUM(x) DESC LIMIT 1`
  against `ORDER BY x DESC LIMIT 1`; the two are the same query and differ on the data only by how ties are ordered.
- Not checked: 327 pairs fail inside the checker on our cut-off probes (`OFFSET (SELECT ...)`), 61 use `rowid` in a table
  without a usable primary key, 20 do not parse (table named `order`, ...).
- Effect on detection: none worth reporting.  The data test already removes what the checker removes (5 of 7), so false
  alarms do not come from equivalent readings.  The check is useful as the "structure" layer of the definition (13 groups
  that the data test drops are real decisions on other data) and as an audit of the probes.

## Data condition for the two rules over a linking table (`triggers.linked_both_ways`, 2026-12-08) — adopted

Where the false alarms on AMBROSIA "vague" questions come from (T10, 1,118 clear questions, 317 flagged): 72% are rule
groups, not word groups; the largest single source is "every P or Q, through T" (each one with its own, or only what all
have in common), 138 firings in 48 databases, most with p near 1.0 on questions with no quantifier.
Cause: the rule was proposed for any table with two foreign keys and few own columns.  In 129 of the 138 firings the data
is not many-to-many (a concert has one city and one country), so "the country common to all cities" is not a reading.
Of the 408 correct firings on scope questions, 386 are many-to-many in the data.

Change: the rules "every P or Q, through T" and "several named P or Q, through T" are proposed only when, in the data,
some P is linked to two Q and some Q to two P.  `TRIG_M2M=0` restores the earlier behaviour.  Stored features are
filtered by `triggers.current(f)` (used by `detector.score`, `detector.findings`, `ambiguity_score.components`), so no
inference was rerun.  The training rows were not rebuilt (rows of the dropped groups are still in `trigpairs_sk.json`).

Decided on the dev split (AMBROSIA few-shot / dev F1 73.7 -> 76.1), then measured, T10, before -> after:

| | before | after |
|---|---|---|
| AMBROSIA test, full | 74.1 (P 68.5 R 80.7) | 76.0 (P 72.7 R 79.7) |
| attachment / scope / vague | 78.5 / 88.9 / 57.7 | 78.7 / 88.5 / 61.8 |
| vague precision | 46.9 | 53.5 |
| AmbiQT heldout / tables | 66.3 / 86.6 | 66.3 / 86.6 |
| BIRD written, stored rules | 59/88, 7/44 | 58/88, 7/44 |
| BIRD written, with gap rules | 66/88, 10/44 | 66/88, 10/44 |
| samples of the LLM table: scope+att / vague / three types / AmbiQT | 85.3 / 58.1 / 72.3 / 78.2 | 85.3 / 65.8 / 76.5 / 78.6 |
| AUROC AMBROSIA / vague | 0.877 / 0.743 | 0.889 / 0.796 |
| rewrites ordered | 86.7% | 88.9% |

Tried on the same day, not adopted:
- wording condition for the same rule (a quantifier word must be in the question): AMBROSIA +1.6 but dev unchanged and
  three correct BIRD flags lost (plural definites such as "the officers" also carry the ambiguity).
- "kinds of T by C" (a condition after "A and B") only when the question names values of C: dev 76.1 -> 75.6; in 105 of
  the correct attachment firings no value of C is named.
- pure linking tables only (no own columns): loses 49 of 408 correct scope firings.

## Where word-meaning ("vague") questions are lost; routing estimate; latency (2026-12-08)

Coverage check on the 373 ambiguous AMBROSIA vague test questions (T10): the two gold queries of a question differ in some
columns or tables; a word group "joins the readings" when one member is on each side.
right group and flagged 243 (65%); right group but offline strength < 0.5: 58 (16%); right group, strong, read as not open:
50 (13%); no group joins the readings: 22 (6%).  So the offline space has the knowledge in 94% of the cases.
With rules never firing on these questions the set would be at F1 69.9 (P 70.1, R 69.7); now 61.8.
Recombining the model's own outputs without the offline strength (drop it, lower it to 0.3, min / product of reader,
relevance, entropy) does not help: dev 76.1 -> 67..72, AmbiQT held-out 66.3 -> 52..62.  Not adopted; the strength gate stays.

Routing estimate (user decision 2026-12-08: part of the questions may go to a large model if accuracy is higher and
tokens fewer than LLM-only).  Simulation from stored answers of Claude Opus 5.5 (separated protocol) on the 1,101 sampled
questions; thresholds were picked on these test samples, so the numbers are optimistic.  F1 (share sent to the LLM):

| policy | structure 429 | word meaning 372 | AmbiQT 300 | all |
|---|---|---|---|---|
| ours only (T10) | 85.3 (0%) | 65.8 (0%) | 78.6 (0%) | 77.1 (0%) |
| Opus only | 80.5 | 94.2 | 94.0 | 88.5 (100%) |
| send if score in 0.1-0.9 | 86.2 (2%) | 80.9 (60%) | 88.6 (38%) | 85.3 (31%) |
| send if a word group >= 0.05 or another rule fires, and no structure rule fires | 85.9 (1%) | 84.8 (81%) | 94.5 (73%) | 88.0 (48%) |
| send unless a structure rule fires | 89.5 (69%) | 84.8 (94%) | 94.0 (100%) | 89.4 (86%) |

Latency of the detector, T10, one GPU (shared), BIRD databases with 18 / 72 / 89 / 136 groups: one question at a time,
median 0.4 / 1.4 / 3.0 / 1.2 s; in a batch of 32: 0.10 / 0.45 / 0.20 / 0.31 s per question.  Every group is one
forward pass with the question, so the time grows with the number of groups.  CPU was not measured (stopped after an hour).
LLM baselines: about 550 prompt tokens per question when 40 questions of one database share the schema in one context;
75-88k subagent tokens per bundle of about 40 questions as measured.

Pilot `group_pairs_llm.py` (task `group_pairs1`): 40 training databases, 106 strong word groups, questions written by
Claude Sonnet 5.5 subagents (176k subagent tokens): 211 open, 362 named (one per member, and one naming all members),
419 none (the question with another group) -> `.cache/group_pairs1.json`, 992 rows.
`trigpairs_u.json` = trigpairs_sk + 3 x group_pairs1 (67,134 rows); run U10 = one run from scratch on it.

## U10: from scratch with the pilot word-group questions (2026-12-09) — not adopted

`JOINT_TAG=U READ_EXTRA=.cache/trigpairs_u.json READ_EXTRA_X=1 python joint.py train 10` (27,585 steps), then score.
Both columns with the many-to-many data condition, fixed rule 0.5, one seed each:

| F1 | T10 | U10 |
|---|---|---|
| AMBROSIA few-shot (dev) | 83.6 | 80.4 |
| AMBROSIA test, full | 76.0 | 76.6 |
| attachment / scope / vague | 78.7 / 88.5 / 61.8 | 79.5 / 89.0 / 62.0 |
| ambiqt-dev / heldout / tables | 58.8 / 66.3 / 86.6 | 56.7 / 61.0 / 86.6 |
| BIRD written, with gap rules | 66/88, 10/44 | 62/88, 9/44 |
| samples: structure 429 / vague 372 / three 801 / AmbiQT 300 | 85.3 / 65.8 / 76.5 / 78.6 | 87.5 / 65.2 / 77.5 / 79.2 |
| vague: right group, strong, read as not open | 50 | 44 |

The target (vague questions) does not move, both dev sets go down, AmbiQT held-out loses 5 points (more false alarms:
FA 11.5% -> 14.9%) and BIRD loses 4 correct flags.  992 written rows, weighted three times, do not teach the reading that is
missing; they shift the model towards "open".  T10 stays the delivered checkpoint.  `joint_U10.pt` deleted.

## WK10: questions for weak groups, so that the model replaces the strength gate (2026-12-09) — not adopted

Idea: the read head has never seen a weak group together with a question that uses its word, so a fixed gate
(strength >= 0.5, judged offline) is needed.  `group_pairs_llm.py export_weak / ingest_weak` (task `group_pairs2`, Claude
Sonnet 5.5 subagents, about 200k subagent tokens): 59 training databases, 365 weak groups, 2 questions each that use
the group's word, label 1 (not open) -> `.cache/group_pairs2.json`, 730 rows.
`trigpairs_wk.json` = trigpairs_sk + 3 x group_pairs1 + 3 x group_pairs2 (69,324 rows); WK10 = one run from scratch.

| F1 | T10, gate | WK10, gate | WK10, no gate |
|---|---|---|---|
| AMBROSIA dev | 76.1 | 73.3 | 70.1 |
| ambiqt-dev | 58.8 | 55.6 | 54.6 |
| vague (P / R) | 61.8 (54 / 73) | 61.9 (55 / 71) | 63.6 (52 / 81) |
| AMBROSIA test | 76.0 | 76.6 | 76.7 |
| ambiqt-heldout / tables | 66.3 / 86.6 | 65.0 / 87.5 | 60.6 / 86.0 |
| BIRD written, stored rules | 75.8 | 74.8 | 79.3 |

Both dev sets go down with and without the gate; the target moves by at most 1.8 points; without the gate AmbiQT
held-out loses 5.  The model does not learn to replace the offline strength from 730 rows.  T10 with the gate stays.
`joint_WK10.pt` deleted.  With this, four attempts on word-meaning questions without an LLM at query time have been
made (data condition: adopted, +4; wording condition, written questions for strong groups, questions for weak groups: no).

## Routing to a large model, held-out (`route_eval.py`, 2026-12-09)

Parameters chosen on one half of the databases, measured on the other half, both ways; stored answers of Claude Opus 5.5
(separated protocol on AMBROSIA), detector T10.  F1 (share of questions sent):

| rule | structure 429 | word 372 | AmbiQT 300 | all 1,101 |
|---|---|---|---|---|
| detector only | 85.3 (0%) | 65.8 (0%) | 78.6 (0%) | 77.1 (0%) |
| Opus only | 80.5 | 94.2 | 94.0 | 88.5 (100%) |
| send when the score is in a band, at most 20% | 86.5 (3%) | 77.7 (33%) | 88.1 (26%) | 84.3 (19%) |
| band, at most 35% | 86.9 (3%) | 81.7 (56%) | 90.6 (38%) | 86.4 (31%) |
| band, at most 50% | 87.3 (3%) | 84.0 (75%) | 90.8 (57%) | 87.3 (42%) |
| send when a word group is in play and no structure rule fires, at most 35% | 85.3 (0%) | 83.2 (60%) | 91.4 (48%) | 86.4 (34%) |
| same, at most 50% | 85.3 (0%) | 83.6 (82%) | 93.9 (74%) | 87.2 (48%) |
| send unless a structure rule fires (no parameter) | 89.5 (69%) | 84.8 (94%) | 94.0 (100%) | 89.4 (86%) |

A third of the questions sent recovers 9.3 of the 11.4 points between the detector and Opus.  Only the rule without a
parameter is above Opus alone (89.4 vs 88.5), and it sends 86%.  On word questions routing stops at about 84: the
questions it keeps are the detector's own false alarms from rules, which are never sent.  Shares are questions, not tokens.

## One narrow judgement sent to a large model (`route_narrow.py`, 2026-12-09) — pilot, does not reach the whole-question LLM

Design: the detector decides rule groups itself; for every word group the question touches (P(not none) >= 0.5, at most 4)
the LLM sees only the question and the members of the group (about 140 prompt tokens per question instead of the whole
schema) and answers one / all / none / open.  372 AMBROSIA word-meaning questions (93 ambiguous), 38 jobs of 10 questions,
separated protocol; Claude Sonnet 5.5 (about 230k subagent tokens) and Claude Opus 5.5 (about 240k).  F1 (P / R):

| | Sonnet 5.5 | Opus 5.5 |
|---|---|---|
| whole question with the full schema (baseline) | 75.3 (63 / 94) | 94.2 (93 / 96) |
| narrow, every touched group (2.87 groups per question) | 76.3 (69 / 85) | 78.1 (70 / 88) |
| narrow, groups with strength >= 0.5 (1.40 per question) | 80.0 (83 / 77) | 79.8 (79 / 81) |
| narrow, strength >= 0.7 (1.11 per question) | 80.2 (91 / 72) | 81.4 (89 / 75) |
| narrow (every touched group) + the detector's rule groups | 69.9 | 70.6 |
| detector only | 65.8 (56 / 81) | |

- On the group that joins the two gold readings Opus answers "open" for 80 of the 87 questions where it was sent.
- 33 of its 35 false alarms are "open" on another group of the database (resource: url or title; story: title or
  content), which AMBROSIA does not label; the strength gate removes most of them and costs recall.
- In the narrow form Sonnet equals Opus, and both stay near 80; the 94 of Opus needs the whole question and schema.
- The detector's own rule false alarms cost 8 to 10 points when its verdict is added: the system as designed is at 70.

## The intent space as context for a large model (`llm_space.py`, 2026-12-09) — pilot, no gain

Claude Opus 5.5, same instruction and full schema as the baseline, plus the candidate decisions of the question (rule groups
with P(open) >= 0.1, touched word groups with strength >= 0.3; readings shown, the detector's verdict not shown; 1.22
candidates per question, none for 107 of 300).  150 structure and 150 word-meaning AMBROSIA questions, 30 jobs of 10
questions from different databases, about 342k subagent tokens.  F1 (P / R) on the same questions:

| | detector only (T10) | Opus, schema + question | Opus + candidate decisions |
|---|---|---|---|
| structure, 150 | 85.5 (87 / 84) | 82.7 (90 / 77) | 80.0 (81 / 79) |
| word meaning, 150 | 63.5 (56 / 73) | 90.7 (89 / 92) | 90.9 (88 / 95) |
| both, 300 | 75.9 | 86.0 | 84.5 |

No gain; on structure questions precision falls by 9 points and recall rises by 2.  When Opus calls a question ambiguous it
names one of our candidates in 78 of 94 cases, so it reads them; it still rejects structure candidates that the benchmark
counts as ambiguous ("one clearly dominant reading").  Its weakness on structure questions is the judgement, not a missing
candidate.  Same direction as the BIRD run of 2026-12-05 (Sonnet: 83.4 -> 84.4).  Caveat: the baseline jobs held about two
questions of one database, these ten questions of different databases; differences of 2 points are within that.

## Rule false alarms on word-meaning questions, second round; latency fix (2026-12-09)

"kinds of T by C" (a condition after "A and B": the last-named kind only, or both) is the largest remaining source: 70
firings on clear AMBROSIA vague questions.  Tried, T10, none adopted (dev = AMBROSIA dev, now 76.1):
- the data test on probe queries for every set (drop groups whose readings give the same result): AMBROSIA 76.0 -> 76.2,
  dev 82.4, but AmbiQT held-out 66.3 -> 10.8.  AmbiQT's ambiguity is duplicated columns with the same content, which
  our definition does not count; the test stays on for BIRD only, as before.  (No probes exist for 467 AMBROSIA test databases.)
- only on true category columns (values repeat): 88 of the 92 false firings are on "all distinct" name columns of small
  referenced tables, but so are 219 of the 336 correct firings on attachment questions: attachment 78.7 -> 71.7, vague +3.6.
- "all distinct" columns only when a row is referenced twice from another table: attachment 76.3, vague 64.3, dev 75.6.
- a condition word after the coordination: strict list attachment 66.5; with prepositions 76.5 / vague 63.6 / dev 76.1.
The training rows of this rule have open questions that name two values only (128 rows); the distinction that fails is
"two things joined by and, with or without a condition after them", for tables as well as values.

Latency.  The time per question was not the model: `joint.role_scores` rebuilt `xenc.Schema` (a full read of the SQLite
file, 2.3 s for bird__financial) for every call.  Now cached per database (`joint._schema`).  Rule groups whose wording
cue is absent are no longer sent to the model (7-24% of the pairs; their output was already forced to 0).
One question at a time, one shared GPU, BIRD databases with 18 / 72 / 89 / 136 groups, median: before 0.4 / 1.4 / 3.0 /
1.2 s, after 0.14 / 0.64 / 0.23 / 0.42 s (p90 0.16 / 1.14 / 0.27 / 0.58 s).  Outputs equal to the stored features up to 0.02.

## Ablations and cost (2026-12-09, `ablation.py`; T10, stored features)

F1 at the fixed rule 0.5 (precision / recall), one part removed at a time:

| | AMBROSIA all | condition after A and B | each or all | one word, several columns | AmbiQT held-out | AmbiQT tables | BIRD written |
|---|---|---|---|---|---|---|---|
| full detector | 76.0 (73/80) | 78.7 | 88.5 | 61.8 (54/73) | 66.3 (55/83) | 86.6 | 75.8 (89/66) |
| without word groups (rules only) | 65.9 | 78.7 | 88.5 | 15.5 | 6.3 | 25.3 | 52.0 (91/36) |
| without rule groups (word groups only) | 34.2 | 0.0 | 0.0 | 69.9 (70/70) | 71.9 (64/82) | 88.2 | 58.5 (90/43) |
| without the offline strength of word groups | 75.3 | 78.7 | 88.5 | 61.9 (49/85) | 61.3 (48/84) | 84.6 | 78.0 (87/70) |
| without the many-to-many data condition | 74.1 | 78.5 | 88.9 | 57.7 (47/75) | 66.3 | 86.6 | 76.6 |
| without the data test on probe queries (BIRD) | – | – | – | – | – | – | 75.8 |

Both sources are needed (rules carry the two structure kinds, word groups the rest).  Rule groups cost 8 points on
word-meaning questions and 5.6 on AmbiQT held-out through false alarms; the data test changes nothing on the written BIRD
questions at this threshold.

Cost per 1,000 questions.  Prompt sizes are measured (characters / 4); prices are the list prices per million tokens in
the Claude API reference dated 2026-11-03 (Opus 5.5 $4 in / $20 out, Sonnet 5.5 $2 / $10, Haiku 5.5 $0.10 / $0.50);
output counted as 50 visible tokens per question, thinking tokens not counted (not measured).

| | small databases (AMBROSIA, AmbiQT: about 500 prompt tokens) | BIRD (about 3,100 prompt tokens, up to 22,500) |
|---|---|---|
| detector only | 0 tokens; 2.5 to 11 GPU-minutes (0.15-0.65 s per question, one shared GPU) | same |
| Opus 5.5, every question | about $3.0 | about $13.4 |
| Sonnet 5.5, every question | about $1.5 | about $6.7 |
| detector + Opus for 31% of the questions | about $0.9 | about $4.2 |

## Embedding matching for "one word fits several columns" (`emb_match.py`, 2026-12-09) — no gain, not adopted

Question: columns that one word can stand for should be close in an embedding space; can matching replace the offline LLM?
No LLM, no training, CPU.  Three encoders: public DeBERTa-v3-base (mean pooled), the T10 encoder (mean pooled), and
BAAI/bge-large-en-v1.5 (trained for similarity; a diagnostic only, not part of the system).  AMBROSIA vague test.

| | bge-large | DeBERTa base | T10 encoder |
|---|---|---|---|
| pairs: gold pair is rank 1 / in top 3 among all pairs of the database | 6% / 17% | 6% / 12% | 7% / 14% |
| pairs: median rank (about 320 pairs per database), AUROC gold vs other pairs | 29, 0.679 | 46, 0.613 | 35, 0.628 |
| detect: span matches two elements, logistic regression fitted on 162 few-shot questions: AUROC, F1 | 0.616, 22.0 | 0.546, 12.9 | 0.603, 0.0 |
| detect: the same features added to our score: AUROC, F1 (ours alone 0.796, 61.8) | 0.806, 56.3 | 0.791, 58.3 | 0.824, 59.4 |
| strength: correlation of member cosine with the offline LLM strength | 0.33 | 0.19 | 0.08 |
| strength: cosine gate instead of the LLM strength, vague / AmbiQT held-out F1 (LLM gate 61.8 / 66.3, no gate 61.9 / 61.3) | 61.9 / 61.4 | 61.1 / 59.8 | 61.9 / 61.5 |
| strength: LLM strength or cosine | 62.1 / 64.5 | 61.9 / 66.3 | 61.9 / 66.3 |

Why (from the printed examples): closeness is not interchangeability.  The closest pairs are complements that no question
confuses (firstname ~ lastname 0.89, startdate ~ enddate 0.82, borrowerid ~ lenderid 0.92), while gold pairs are often far
apart and only meet in the question's word (bodypartaffected ~ conditionname 0.50 for "diagnosis", brand_name ~ camera_type
0.53 for "model").  Online, similarity of a span to the elements is higher for the clear rewrites, which name a column
(AUROC of the raw features below 0.5).  Limits: element text is the name only (no values, no descriptions); spans are
embedded without context; the online test is one simple detector, not every possible procedure.

## Column descriptions by an LLM, then embedding matching (`emb_desc.py`, `emb_match.py` with DESC, 2026-12-09) — not adopted

User's idea: the column name carries little; let an LLM describe every column offline (seeing stored values) and match the
question to the descriptions with embeddings.  Task `col_desc1`, Claude Sonnet 5.5 subagents, 71 databases (50 sampled
AMBROSIA vague test databases = the 372 questions of the Opus comparison, 21 few-shot databases), 2,102 elements, each with
one sentence ("d") and 3-6 everyday phrases ("w"); 304k subagent tokens (about 4.3k per database) -> `.cache/col_desc1.json`.
An element is matched by its best text.  93 ambiguous of 372 questions; ours 65.8 (AUROC 0.837), Opus 5.5 94.2.

| element text | bge-large: gold pair rank 1 / median rank; F1 embedding only; F1 with our score | T10 encoder | DeBERTa base |
|---|---|---|---|
| name | 5% / 18; 46.4; 64.9 | 9% / 33; 4.2; 65.7 | 9% / 39; 21.1; 65.1 |
| name + sentence | 14% / 10; 36.7; 69.9 | 16% / 19; 2.1; 67.0 | 12% / 27; 6.8; 61.9 |
| name + phrases | 25% / 5; 26.3; 61.8 | 23% / 8; 12.0; 58.1 | 28% / 10; 12.6; 57.8 |
| name + sentence + phrases | 28% / 4; 26.9; 62.7 | 29% / 8; 11.8; 56.3 | 18% / 15; 2.1; 57.9 |

Descriptions help the offline step (which columns can one word mean: median rank 18 -> 4 of about 290 pairs) but stay far
below the LLM word groups (94% coverage).  They do not help the online step: a clear rewrite that names a column matches the
same two elements, and no similarity feature separates "left open" from "named" (AUROC 0.27-0.58).  The gains with our
score (bge 69.9, T10 67.0) rest on a regression fitted on 162 questions and 372 test questions; not a result.

## Decision by type of ambiguity, from stored answers (`route_eval.py`, "by type" rows, 2026-12-09)

User's design: a short list of ambiguity types, one score per type and question, each type decided by its own mechanism.
Simulation: structure and calculation types by the detector's rules, the word type by Claude Opus 5.5 (stored whole-question
answers); the question is flagged when any type fires.  No fitted parameter.  F1 (share sent to the LLM):

| | structure 429 | word 372 | AmbiQT 300 | all |
|---|---|---|---|---|
| detector only | 85.3 | 65.8 | 78.6 | 77.1 (0%) |
| Opus 5.5 only | 80.5 | 94.2 | 94.0 | 88.5 (100%) |
| by type, LLM called when a word group concerns the question | 85.3 (0%) | 80.9 (100%) | 87.7 (89%) | 84.7 (58%) |
| by type, LLM called unless a structure rule fires | 89.0 (69%) | 80.9 (94%) | 88.3 (100%) | 86.4 (86%) |
| LLM answer replaces the detector unless a structure rule fires (earlier row) | 89.5 | 84.8 | 94.0 | 89.4 (86%) |

With one score per type and "any type fires", the rule types' false alarms on word questions stay in the result: the word
category is 80.9, not the 94.2 of Opus alone.  The per-type design needs rule types that stay silent on word questions
(72% of the detector's false alarms there come from rules); the LLM cannot veto them without giving up the separation.

## More questions for the rule "a condition after 'A and B'" (`attach_data.py`, pilots 2026-12-10)

Largest source of rule false alarms on word-meaning questions: 70 + 12 firings of "kinds of T by C" / 'condition on "W"'
on clear AMBROSIA vague test questions, all of the kind "two things joined by and, no condition to attach".  Training
rows had 192 open questions of one form and "none" rows without "and".  (The forms to add were chosen after reading
these test false alarms; the first prompt quoted three of them and was replaced before any job ran.)
Task `attach1`, Claude Sonnet 5.5 subagents, 40 Spider training databases, 101 rule groups, 231k subagent tokens:
3 open (varied forms), 3 resolved, 6 joined-but-nothing-to-decide per group -> `attach1_pairs.json`, 1,140 rows.
Pilots: T10 continued for 1,500 steps, 8 new rows per batch of 32 (`hard_pilot.py`), one GPU, then `tag_report.py`.

| F1 | T10 | control (no new rows) | all 1,140 rows | without the third kind of "joined" (950) | all + "all" variants of open (1,329) |
|---|---|---|---|---|---|
| AMBROSIA few-shot (dev) | 83.6 | 83.1 | 84.8 | 83.8 | 87.2 |
| AMBROSIA test | 76.0 | 75.1 | 75.7 | 75.9 | 79.1 |
| attachment (P / R) | 78.7 (78 / 79) | 78.8 | 76.8 (84 / 71) | 76.3 (84 / 70) | 86.6 (83 / 90) |
| scope | 88.5 | 87.3 | 86.3 | 88.6 | 87.5 |
| vague | 61.8 | 60.1 | 64.2 | 62.4 | 64.2 |
| ambiqt-dev / heldout / tables | 58.8 / 66.3 / 86.6 | 58.7 / 67.4 / 86.5 | 59.1 / 66.9 / 86.8 | 56.7 / 67.8 / 87.1 | 56.9 / 67.9 / 86.9 |
| BIRD written: recall, false alarms | 58/88, 7/44 | 54/88, 5/44 | 56/88, 7/44 | 52/88, 6/44 | 56/88, 6/44 |

The first two pilots lost attachment recall: 42 of the 44 lost questions contain "all" or "every" ("List all hotels and
pods that cost 150."), and the written rows had "all / every" in 1 of 285 open, 84 of 285 resolved and 185 of 380 joined
questions (the prompt's examples carried the word).  Fix without an LLM: every open question that starts with show / list /
give me / ... gets a copy with "all" (189 rows) -> `attach1c_h.json`.  Next: one run from scratch on
`trigpairs_aw.json` = trigpairs_sk + 3 x attach1c (68,145 rows), tag AW.

### AW10: one run from scratch on the added rows (2026-12-10)

`JOINT_TAG=AW READ_EXTRA=.cache/trigpairs_aw.json READ_EXTRA_X=1 python joint.py train 10` (27,709 steps, GPU 4), then
`tag_report.py score` and `tag_report.py`.  All four columns are single runs from the public base model, seed 10; U10 and
WK10 (two earlier data variants) are shown to give the spread between such runs.

| F1 | T10 (delivered) | U10 | WK10 | AW10 |
|---|---|---|---|---|
| AMBROSIA few-shot (dev) | 83.6 | 80.4 | 81.2 | 85.4 |
| AMBROSIA test | 76.0 | 76.6 | 76.6 | 79.7 |
| attachment (P / R) | 78.7 (78 / 79) | 79.5 (75 / 85) | 78.0 (73 / 83) | 85.9 (85 / 87) |
| scope | 88.5 | 89.0 | 89.8 | 89.2 |
| vague | 61.8 | 62.0 | 61.9 | 64.9 |
| ambiqt-dev (false-alarm rate) | 58.8 (0.155) | 56.7 (0.263) | 55.6 (0.252) | 54.3 (0.281) |
| ambiqt-heldout | 66.3 | 61.0 | 65.0 | 63.0 |
| ambiqt-tables | 86.6 | 86.6 | 87.5 | 86.0 |
| BIRD written: recall, false alarms | 58/88, 7/44 | 52/88, 7/44 | 58/88, 9/44 | 56/88, 10/44 |

AMBROSIA gains are outside the spread of the other runs (attachment +6.4 over the best, test +3.1, dev +1.8).  AmbiQT dev
and heldout are the lowest or second lowest of the four, and BIRD false alarms the highest (10/44); T10 is the outlier on
ambiqt-dev (U10, WK10 and AW10 all have a false-alarm rate near 0.26).  Not adopted yet: `checkpoints/` still delivers T10,
`.cache/joint_AW10.pt` is kept.

Decision by type with AW10 (`JOINT_TAG=AW python route_eval.py opus`, same 1,101 questions, stored Claude Opus 5.5 answers):

| F1 (share sent to the LLM) | structure 429 | word 372 | AmbiQT 300 | all 1,101 |
|---|---|---|---|---|
| detector only, T10 | 85.3 | 65.8 | 78.6 | 77.1 (0%) |
| detector only, AW10 | 89.8 | 72.1 | 81.4 | 81.9 (0%) |
| Claude Opus 5.5 only | 80.5 | 94.2 | 94.0 | 88.5 (100%) |
| by type, LLM when a word group concerns it, T10 | 85.3 | 80.9 | 87.7 | 84.7 (58%) |
| by type, LLM when a word group concerns it, AW10 | 89.8 | 87.3 | 88.9 | 88.8 (57%) |
| by type, LLM unless a structure rule fires, AW10 | 91.2 | 87.3 | 89.5 | 89.6 (86%) |

**Adopted (2026-12-10, user decision): AW10 is the delivered checkpoint.** `checkpoints/joint_AW10.pt` (hard link, SHA256SUMS);
run everything with `JOINT_TAG=AW`. T10 stays in `checkpoints/` for the earlier tables. Still to recompute with AW10: the
gap-rule BIRD numbers (`gaps_e2e.py feats`), the edit report (`score_edits.py run`, `settle`) and the latency table.

AW10, remaining numbers (`TRIG_GAPS=1 python gaps_e2e.py feats`, `score_edits.py run`, `settle`, then the two `report`s; GPU 4):

| | T10 | AW10 |
|---|---|---|
| BIRD written, stored rules | 58/88, 7/44 | 56/88, 10/44 |
| BIRD written, with gap rules | 66/88, 10/44 (F1 80.5) | 63/88, 12/44 (F1 77.3) |
| BIRD dev flagged, with gap rules | 30.6% | 33.3% |
| ladder k=0..3 (max); steps up | 0.471 0.510 0.577 0.666; 53% | 0.478 0.480 0.491 0.532; 50% |
| settle, below 0.5: group text / free text / other question / other decision | 85% / 43% / 7% / 29% | 94% / 55% / 8% / 30% |
| clarify (max): lower / higher | – | 61.2% / 32.8% (detected questions: 74.2% lower) |

Worse with AW10: BIRD (3 fewer found, 2 more false alarms) and the ladder (the score rises less as more parts are left open).
Better: a stated reading settles the decision more often (group text 85% -> 94%, free text 43% -> 55%) with the controls unchanged.

## Use cases per column and table + embedding matching (`usecase.py`, `usecase_match.py`, `usecase_groups.py`; pilot 2026-12-10, not adopted)

Idea (user): offline, write SQL queries that use each column or table and translate them into questions; online, embed the
question and match; a question that matches the use cases of two elements is ambiguous.
Task `usecase1`, Claude Sonnet 5.5 subagents, 20 AMBROSIA "vague" databases (10 few-shot for thresholds, 10 test), 480 elements,
3 use cases each = 1,440 (SQL, question, words that stand for the element); all SQL valid, all word spans inside their question.
237k subagent tokens (11.8k per database).  The prompt has no benchmark question and no database name (AMBROSIA names carry the
vague word, e.g. `vague_2cols_cost`; job files are `db00..db19`).  Note: `emb_desc.py` did put the database name in its prompt,
so the description numbers above were measured with that hint.

Test databases: 60 questions, 15 ambiguous.  Thresholds chosen on the 74 few-shot questions.

| decision | bge-large-en-v1.5 | our encoder (AW10) |
|---|---|---|
| whole question vs use-case questions: two best elements almost equally close | 33.3 (P 22 R 73) | 27.1 |
| some phrase of the question close to two elements, almost equally | 35.3 (P 25 R 60) | 36.1 |
| the same, and no other phrase prefers one of the two | 37.0 (P 42 R 33) | 36.1 |
| our detector AW10, same questions | 88.2 (P 79 R 100) | |

The two best elements are the two of the reference SQL in 20% (whole question) / 33% (best phrase) of the ambiguous questions:
table names and common words ("movies", "order") match two elements more closely than the vague word does.

With the two columns or tables GIVEN (from the reference SQL), bge: AUROC of "no phrase prefers one of the two" 0.996, of
"best match of either is low" 0.999, of "a phrase is close to both" 0.476.  So matching separates "named" from "left open"
once the pair is known; it does not find the pair.
With OUR word groups (strength >= 0.5, 3.8 per question) instead of the reference pair: matching only 60.0 (P 48 R 80) with
use cases, 52.9 with names only; "open by the model AND by matching" 88.2 = unchanged.  Other strong groups of the database
also have a phrase close to both members and no preference.  These 20 databases are easy for the detector (88 here, 64.9 on
all vague test questions), so the pilot cannot show a gain where the detector fails.

### Errors of AW10 on "one word, several columns or tables" by cause (AMBROSIA vague test, 373 ambiguous + 1,118 clear)

Word groups per question 9.8, strong (>= 0.5) 3.5, strong and the pair of the reference SQL 0.90.
False alarms 200 (17.9% of clear): another word group fires 78 (+15 with a rule group, +4 with the right group);
a rule group only 65; the right word group read as left open 33 (+5 with a rule group).
Misses 98 (26.3%): the right group exists but strength < 0.5: 44; strong but read as not left open: 38; no group for the pair: 16.
So 60 of 98 misses and about 97 of 200 false alarms are offline (which groups exist and count as strong), 38 + 38 are the
online reading, 65 to 85 false alarms are rule groups.

## Intent components as SQL fragments (`components.py`, 2026-12-10, first step)

Direction (user): represent an intent by SQL templates built from components, each with one meaning; different joins are
different meanings.  `python components.py <database>` lists, without an LLM: elements (`SELECT t.c FROM t`), joins (one
foreign-key link each) and, for two tables linked in more than one way, an exclusive group whose readings are the join
paths (flight_4: airports - routes by `dst_apid` or by `src_apid`).  Databases with such a group: 45 of 196 AMBROSIA test,
28 of 30 AmbiQT held-out.  Open: wrong links in the stored foreign keys give wrong paths (bird__financial:
`card.card_id = loan.duration`); the readings of the other rule groups are still text, not SQL; no component has a
description yet.

### Every reading as a SQL template (`components.py`, 2026-12-10)

`templates(db, group)` gives one SQL template per reading for every rule group kind, the multi-path join groups and the
stored word groups; `:a :b :v :n :k` are values the question supplies and `<...>` is a part the rule does not fix.
`difference(sqls)` names the clauses in which the readings differ (output, tables and joins, row filter, grouping, group
filter, order, how many).  Joins come from `triggers._fk_pairs` (declared keys, undeclared only when the names agree).
Check with `TRIG_GAPS=2` on 311 databases (AMBROSIA, AmbiQT, 11 BIRD dev): 13,684 groups (10,375 rule, 3,309 word), all
have templates; 10,561 run on their database (`EXPLAIN`), 3,123 contain a `<...>` part and are not run, 0 fail.
Readings differ in: output 3,854; row filter 2,437; row filter + order + how many 1,987; group filter + order + how many
1,276; tables and joins 1,206; output + grouping + group filter 1,030; output + tables and joins 947; others 947.
`Detector.detect` now returns `sql` and `differs in` with every finding (scores unchanged).
Not done: the model still reads the text of a reading, not the template; no component has a description yet.

## Readings as SQL templates as the model's input (2026-12-11) — not adopted

Two runs from scratch, same 68,145 read rows and recipe as AW10, only the group text differs (`sql_text.py build`,
`TRIG_TEXT=sql|both`, `READ_LEN=192`; GPUs 4 and 5, about 2 h each including scoring). SQ10 = group name + one SQL template
per reading; SB10 = reading text + SQL template. F1, fixed rule 0.5:

| | AW10 (text) | SQ10 (SQL only) | SB10 (text + SQL) |
|---|---|---|---|
| AMBROSIA few-shot | 85.4 | 85.6 | 86.2 |
| AMBROSIA test | 79.7 | 79.9 | 79.2 |
| attachment | 85.9 | 89.0 | 84.3 |
| scope | 89.2 | 90.9 | 90.5 |
| vague (P / R, false alarms) | 64.9 (58 / 74, 17.9%) | 62.1 (53 / 75, 21.9%) | 63.2 (56 / 73, 19.5%) |
| AmbiQT dev | 54.3 | 55.3 | 53.4 |
| AmbiQT heldout | 63.0 | 60.9 | 61.7 |
| AmbiQT tables | 86.0 | 85.2 | 84.6 |
| BIRD written, stored rules | 56/88, 10/44 | 55/88, 13/44 | 52/88, 8/44 |
| BIRD dev flagged | – | 32.3% | 23.4% |

Same 1,101 questions as the Claude Opus 5.5 comparison (`JOINT_TAG=<X> TRIG_TEXT=<mode> READ_LEN=192 python route_eval.py opus`),
F1 (share sent to the LLM):

| | structure 429 | word 372 | AmbiQT 300 | all 1,101 |
|---|---|---|---|---|
| detector only, AW10 | 89.8 | 72.1 | 81.4 | 81.9 (0%) |
| detector only, SQ10 | 92.7 | 64.4 | 79.6 | 79.8 (0%) |
| detector only, SB10 | 88.5 | 65.8 | 82.2 | 79.4 (0%) |
| Claude Sonnet 5.5 only (earlier runs; no total stored) | 46.9 | 75.3 | 85.9 | – |
| Claude Opus 5.5 only | 80.5 | 94.2 | 94.0 | 88.5 (100%) |
| by type, LLM when a word group concerns it, AW10 | 89.8 | 87.3 | 88.9 | 88.8 (57%) |
| by type, same, SQ10 | 92.7 | 80.6 | 88.9 | 87.9 (57%) |
| by type, same, SB10 | 88.5 | 84.0 | 89.8 | 87.5 (57%) |
| by type, LLM unless a structure rule fires, AW10 / SQ10 / SB10 | 91.2 | 87.3 / 81.7 / 84.0 | 89.5 / 89.5 / 90.4 | 89.6 / 88.4 / 88.9 (86%) |

SQL only helps the two structure types (+3.1 attachment, +1.7 scope; +2.9 on the 429 sample) and costs the word type
(readings differ by one column name, the templates are nearly the same string) and BIRD false alarms. Text + SQL is not
better than text on any group of sets. AW10 stays delivered. The SQL templates stay as the explanation attached to every
finding (`detector.py`), not as model input. Gap-rule BIRD numbers were not computed for SQ10 / SB10.

## Strength of word groups judged again (2026-12-11, `strength6.py`) — no gain, not adopted

Reason for the pilot: 157 of the 298 errors of AW10 on word questions come from the offline strength. Correction of an
earlier statement: the relation judge (`verify3.py`) already saw every group of a database in one call (at most 25); what
it also saw is the database name, which for AMBROSIA contains the vague word. Two new judgements without the name, Claude
Sonnet 5.5 subagents, 21 few-shot databases, 200 groups, 42 jobs in 8 bundles, 228k subagent tokens (estimate was 100k):
`plain` = the verify3 prompt without the name; `compare` = pick the few open groups first, then rate all groups.
Stored outputs of AW10 are reused, only the strength changes. 162 few-shot word questions, 41 ambiguous, F1 (P / R):

| strength | all groups | word groups only | AUROC |
|---|---|---|---|
| stored = (open judge + relation judge) / 2, both saw the name | 72.9 (70 / 76) | 77.9 (83 / 73) | 0.902 |
| old open judge alone | 66.7 | 71.2 | 0.893 |
| old relation judge alone | 63.3 | 65.7 | 0.841 |
| new relation judge alone, plain | 66.7 | 69.4 | 0.846 |
| new relation judge alone, compare | 65.8 | 68.6 | 0.871 |
| (open judge + new plain) / 2 | 72.9 (70 / 76) | 77.9 (83 / 73) | 0.901 |
| (open judge + new compare) / 2 | 69.9 (69 / 71) | 74.7 (82 / 68) | 0.908 |

- The name in the relation judge's prompt made no difference (same decisions with and without it). The open judge
  (`groups.verified`) still has the name in its prompt; not tested.
- Comparing the groups before rating does not help (one or two questions fewer of 41).
- The benchmark's group is strong in 39 of 41 questions with the stored strength, 31 with plain, 29 with compare. The lost
  ones are pairs every relation judge calls "parts" (start_month / start_year, opening_month / opening_year, city /
  street_address); the benchmark labels them ambiguous, and only the open judge rates them high.

Claude Sonnet 5.5 on the same 1,101 questions, pooled (stored answers; structure 46.9, word 75.3, AmbiQT 85.9): F1 65.3 (P 58 / R 75).
Figure for the paper: `paper/figures/pipeline.py` -> `pipeline.pdf` (offline construction, online decision by type).
Decision by type with Claude Sonnet 5.5 as the large model (AW10, same 1,101 questions, stored answers, LLM when a word group
concerns the question): structure 89.8 (0% sent), word 71.6 (100%), AmbiQT 82.4 (87%), all 81.7 (57% sent).  Detector only
81.9, Sonnet only 65.3.  Sonnet adds nothing over the detector alone; the division needs a model as strong as Opus 5.5.

## External baselines on the split the literature uses (2026-12-11, `ext_baselines.py`, `ext_intentrl.py`, `ext_llm.py`) — pilot

Search for end-to-end baselines: `reports/Ambiguity detection baseline methods.md` (17 prompting pipelines, 8 trained systems).
No published method reports a question-level ambiguous / clear decision with a false-alarm rate; every such number is a re-run.
Test set: the AMBROSIA re-split of IntentRL (arXiv 2511.10453) and AIR (arXiv 2610.24248): 131 ambiguous + 309 clear questions,
85 databases (file from the benchmark authors' share, local only). Attachment questions in this file end with
"Show them in one table."; every system gets the question as in the file. 27 of the 440 are in AMBROSIA's original few-shot
split (our development set, not training data). Flag rule for systems that return SQL: at least two queries run and give
different results (our rule, no published protocol).

- Ours, AW10, all 440: F1 78.7 (P 75.9 / R 81.7), false alarms 11.0%; scope 92.6, attachment 65.4, vague 71.4.
  (Attachment is 85.9 on the original wording; the added sentence is outside the training wording.)
- IntentRL-4B: public weights, authors' prompt / system prompt / decoding, full dump and schema-only context; running.
- Large-model baselines through Claude Opus 5.5 subagents; context = the authors' database dump, no database name; a question
  and its rewrites never share a subagent. Pilot on the first 100 questions of a fixed random order (37 ambiguous):

| | F1 | P | R | false alarms | subagent tokens, 100 questions |
|---|---|---|---|---|---|
| ours AW10 (no LLM) | 78.3 | 84.4 | 73.0 | 7.9% | 0 |
| zero-shot "is it ambiguous" | 76.1 | 79.4 | 73.0 | 11.1% | 261k |
| AmbiSQL detection prompt (authors' prompt and examples) | 74.7 | 63.0 | 91.9 | 31.7% | 344k |
| AIR, re-implemented from the paper's appendix | 81.9 | 73.9 | 91.9 | 19.0% | about 1.75M |

AIR details: Anchor confidence never reached 0.95 (0 of 100), so the Adversary ran for every question; 48 questions got a
second interpretation, 7 a third; 1.55 interpretations and 1.53 different results per question (paper: 1.76 outputs); no SQL
failed. Deviations from the paper: few-shot examples are ours (the paper's are not published; five from AMBROSIA's few-shot
split, databases outside the test split); the SQL calls of one question share a job; no Synthesizer (does not affect the flag).
One Adversary subagent was stopped by a safety classifier and its three jobs were given to a new subagent.

### Backbone: Claude Sonnet 5.5 and Claude Haiku 5.5 on the same 100 questions (2026-12-11)

`python ext_llm.py export <zs|air> <sonnet|haiku> 100`, one subagent per context and stage, then `report <model> 100`.

| 100 questions (37 ambiguous) | F1 | P | R | false alarms | subagent tokens |
|---|---|---|---|---|---|
| ours AW10 (no LLM) | 78.3 | 84.4 | 73.0 | 7.9% | 0 |
| zero-shot, Claude Opus 5.5 | 76.1 | 79.4 | 73.0 | 11.1% | 261k |
| zero-shot, Claude Sonnet 5.5 | 56.2 | 66.7 | 48.6 | 14.3% | 257k |
| zero-shot, Claude Haiku 5.5 | 51.6 | 64.0 | 43.2 | 14.3% | 275k |
| AIR, Claude Opus 5.5 | 81.9 | 73.9 | 91.9 | 19.0% | about 1.75M |
| AIR, Claude Sonnet 5.5 | 41.3 | 50.0 | 35.1 | 20.6% | 1.31M |
| AIR, Claude Haiku 5.5 | at most 26.7 | at most 75.0 | at most 16.2 | at most 3.2% | 0.98M (SQL stage not run) |

By type, F1 (scope = "each or shared", attachment = "what a condition covers", vague = "one word, several columns or tables"):
zero-shot Sonnet 21.1 / 70.0 / 72.0, zero-shot Haiku 20.0 / 66.7 / 66.7, AIR Sonnet 52.2 / 27.3 / 44.4, ours 90.9 / 46.2 / 78.3.

AIR depends on the backbone: Sonnet gave 1.27 interpretations per question (Opus 1.55); its Adversary found a second
interpretation for 27 questions (Opus 48). Haiku found a second interpretation for 8 questions (6 of them ambiguous), so its
flag can be raised for at most 8 questions; the SQL stage (about 430k more tokens) was not run and the row is an upper bound.
One Sonnet subagent of the third Adversary round (13 questions, context c00) was stopped by the provider's safeguards and was
not retried: `.cache/ext_air_sonnet_adv2_skipped.json` marks its two jobs, and a skipped round adds no interpretation. All 13
questions already had two interpretations.

`joint.py`: new option `QSUFFIX=p` appends a sentence that only says how to show the answer ("Show the results in a single
table.", 12 variants, none equal to the benchmark's "Show them in one table.") to a training question with probability p.
Default 0 = the AW10 recipe. Not trained yet.

## Is the offline construction sensitive to the LLM that does it? (`rebuild_model.py`, 2026-12-11)

The stored word groups of the evaluation databases were proposed and rated on 2026-11-24 by GPT-5.4 through a gateway that
no longer exists (`groups.MODEL`); that build cannot be reproduced.  Test: the proposal (PROPOSE, COMPLETE) and the two
strength judges were run again from scratch for the 21 databases of AMBROSIA's few-shot split by Claude Sonnet 5.5 and by
Claude Opus 5.5 (subagents, 84 jobs per model, 372k and 367k subagent tokens).  The database name is hidden (the stored
build saw it).  Look-alike and sibling groups are the stored ones, rated again.  Reading model unchanged (AW10).
`GROUP_TAG=<model>` keeps a build in `.cache/groups_build_<model>/`.

`python rebuild_model.py export <model>` (three rounds) | `report <stored|sonnet|opus>`; 162 word questions, 41 ambiguous:

| Build | Word groups per database | F1, all groups | F1, word groups only | AUROC, word groups | Group holds both readings | ... and rated strong | ... and read as open |
|---|---|---|---|---|---|---|---|
| GPT-5.4, stored (saw the database name) | 9.4 | 72.9 (P 70 / R 76) | 77.9 | 0.901 | 41 / 41 | 39 | 30 |
| Claude Sonnet 5.5 | 8.9 | 61.2 (P 59 / R 63) | 64.9 | 0.862 | 41 / 41 | 31 | 25 |
| Claude Opus 5.5 | 5.5 | 68.9 (P 63 / R 76) | 74.7 | 0.912 | 41 / 41 | 35 | 30 |

Every build finds a group that holds the two readings of every ambiguous question: the proposal step is not sensitive.  The
strength rating is: Sonnet rates the needed group strong for 31 of 41, Opus for 35, the stored build for 39.  Opus proposes
fewer groups and has the best ranking (AUROC) but 4 fewer needed groups pass the fixed strength rule.

## Baselines completed on the 100 questions; one table (`ext_table.py`, 2026-12-11)

AIR with Claude Haiku 5.5, SQL stage run (405k more tokens): F1 26.7 (P 75.0 / R 16.2, false alarms 3.2%), equal to the bound.
IntentRL-4B with schema and rows, all 440: see `python ext_baselines.py report`; on the 100: F1 79.5 (P 68.6 / R 94.6, false
alarms 25.4%).  "Ours + LLM by type" on the 100 with the stored zero-shot answers: Opus 79.4, Sonnet 76.1, Haiku 74.3 (38% sent).
`python ext_table.py 100` prints the table.

## Opus-built word groups on the test databases; AX10 = AW10 recipe + format-suffix training (2026-12-11)

Word groups for the 85 databases of the 440-question split, built by Claude Opus 5.5 with the unchanged PROPOSE / COMPLETE
prompts, database name hidden, no strength judges (`REBUILD_DBS=.cache/ext440_dbs.json NO_STRENGTH=1 python rebuild_model.py
export opus` twice, then `nostrength opus`; 166 jobs, about 0.55M subagent tokens; 5.1 groups per database).  Used with
`GROUP_TAG=opus_ns GROUP_ONLY=1`.  On the few-shot databases this setting gave 75.3 against 72.9 (stored build); on the test
split it does not: 76.9 against 78.7 with AW10 (word questions: 40 found / 21 false alarms against 39 / 16).  Not adopted for
the scores; it is the reproducible build (the stored one was made by GPT-5.4 and saw the database name).
A second prompt that lets the LLM filter its own candidates was tried on the few-shot databases and dropped (Opus 63.4,
Sonnet 37.1: the needed group was proposed and then rejected by the LLM as "parts of one answer").

`JOINT_TAG=AX QSUFFIX=0.3 READ_EXTRA=.cache/trigpairs_aw.json READ_EXTRA_X=1 python joint.py train 10` (27,709 steps, GPU 4).

| F1 | AW10 | AX10 |
|---|---|---|
| 440-question split, all | 78.7 (P 75.9 / R 81.7, FA 11.0%) | 79.3 (P 72.3 / R 87.8, FA 14.2%) |
|   each or shared / what a condition covers / one word, several columns | 92.6 / 65.4 / 71.4 | 92.3 / 80.6 / 67.2 |
| 440-question split, Opus-built groups | 76.9 | 79.3 |
| the 100 pilot questions | 78.3 (FA 7.9%) | 88.0 (P 86.8 / R 89.2, FA 7.9%) |
| the 100, + LLM by type (Claude Opus 5.5 / Sonnet 5.5 / Haiku 5.5; 36% sent) | 79.4 / - / - | 88.9 / 85.3 / 83.8 |
| AMBROSIA few-shot | 85.4 | 87.1 |
| AMBROSIA test (original wording) | 79.7 | 78.3 |
|   attachment / scope / vague | 85.9 / 89.2 / 64.9 | 85.6 / 87.3 / 63.1 |
| ambiqt-dev / heldout / tables | 54.3 / 63.0 / 86.0 | 52.5 / 63.9 / 86.1 |
| BIRD written: recall, false alarms | 56/88, 10/44 | 54/88, 7/44 |

Baselines on the 440: IntentRL-4B with schema and rows 70.1 (P 55.9 / R 93.9, FA 31.4%), schema only 62.4 (FA 30.4%).
On the 100: AIR + Claude Opus 5.5 81.9, IntentRL-4B 79.5 / 74.2, zero-shot Opus 76.1, AmbiSQL + Opus 74.7.
The format-suffix training repairs the questions that end with "Show them in one table." (the sentence itself is not in the
training variants) and costs 1 to 2 points on the original wording (within the spread of single runs).  Not yet decided
which checkpoint is delivered.  `python ext_table.py [100]` prints the table.
Encoder ablation started (same recipe as AX10): EM10 all-MiniLM-L6-v2, EB10 bge-large-en-v1.5, EL10 deberta-v3-large.

## Encoder ablation (2026-12-12)

Same training data and recipe as AX10 (`QSUFFIX=0.3`, `READ_EXTRA=.cache/trigpairs_aw.json READ_EXTRA_X=1`, 10 epochs, one seed),
only the encoder changes. The two large encoders use `JOINT_LR=1e-5 JOINT_BS_ROLE=24 JOINT_BS_READ=16` (55,422 steps instead of
27,709) to fit one GPU, so learning rate and batch size differ from the base runs. Scored on the 440 questions of the AMBROSIA
re-split test with `ext_baselines.py` (`.cache/ext440_ours_<tag>.pkl`).

| Encoder | Tag | Parameters | F1 | P | R | False alarms | Each or shared | What a condition covers | One word, several columns or tables |
|---|---|---|---|---|---|---|---|---|---|
| sentence-transformers/all-MiniLM-L6-v2 | EM10 | 23M | 70.6 | 61.7 | 82.4 | 21.7% | 85.2 | 82.9 | 51.6 |
| microsoft/deberta-v3-base | AX10 | 184M | 79.3 | 72.3 | 87.8 | 14.2% | 92.3 | 80.6 | 67.2 |
| BAAI/bge-large-en-v1.5 | EB10 | 335M | 78.4 | 74.1 | 83.2 | 12.3% | 85.7 | 89.6 | 65.5 |
| microsoft/deberta-v3-large | EL10 | 435M | 82.8 | 75.5 | 91.6 | 12.6% | 92.5 | 89.9 | 69.6 |

DeBERTa-v3-large is the best on every column except false alarms (12.6% against 12.3% for bge-large). The small encoder loses mostly on word questions.
Training time on one GPU: about 1 h (MiniLM), 2 h (bge-large), 3 h (DeBERTa-v3-large).

## Final model (DeBERTa-v3-large, tag EL10): 100-question table and parts of the intent space (2026-12-12)

`python ext_table.py 100` and `python ext_table.py` now include the encoder rows. On the 100 sampled questions the final model
reaches F1 89.5 (P 87.2, R 91.9, 7.9% of clear questions flagged; by type 90.9 / 90.0 / 87.0), against AIR + Claude Opus 5.5 81.9,
IntentRL-4B 79.5, zero-shot Claude Opus 5.5 76.1, AmbiSQL + Claude Opus 5.5 74.7.
Sending word questions to an LLM does not help with this model: + Claude Opus 5.5 88.0, + Sonnet 5.5 86.1, + Haiku 5.5 84.6
(36% of questions sent). 89.5 against 88.0 is one question.

Parts of the intent space on the 440 questions, same stored features (`D.score(f)`, `D.score(f, False)`, largest rule P(open)):

| Intent space | All | Each or shared | What a condition covers | One word, several columns or tables |
|---|---|---|---|---|
| Rule groups + word groups | 82.8 | 92.5 | 89.9 | 69.6 |
| Rule groups only | 74.9 | 92.5 | 89.9 | 32.4 |
| Word groups only | 41.5 | 0.0 | 0.0 | 75.0 |

Observation: on word questions the rule groups cost 5.4 points through false flags (75.0 with word groups only, 69.6 with both).
AUROC of the question score on the 440 questions: 0.938 (base encoder 0.915).

Slides: sources in `slides/` (24 slides: motivation, related work, taxonomy, method, results, ablations).

## Final model (EL10) on the other test sets (2026-12-12)

`JOINT_TAG=EL JOINT_MODEL=microsoft/deberta-v3-large python tag_report.py score`, then `python tag_report.py` (LLM calls disabled).

| Set | EL10 (DeBERTa-v3-large) | AW10 (base, before) | AX10 (base, after) |
|---|---|---|---|
| AMBROSIA few-shot (128/295) | 85.6 | 85.4 | 87.1 |
| AMBROSIA test, original wording (1,149/2,670) | 79.8 (P 76.4, R 83.5, FA 11.1%) | 79.7 | 78.3 |
| - attachment / scope / vague | 87.8 / 88.8 / 64.1 | 85.9 / 89.2 / 64.9 | 85.6 / 87.3 / 63.1 |
| ambiqt-dev / heldout / tables | 59.3 / 67.3 / 84.4 | 54.3 / 63.0 / 86.0 | 52.5 / 63.9 / 86.1 |
| BIRD written: recall, false alarms | 51/88, 6/44 (F1 70.3) | 56/88, 10/44 | 54/88, 7/44 |
| BIRD dev questions flagged | 26.5% | | |

Observation: the large encoder gains on the re-split test (82.8 against 79.3) and on AmbiQT held-out, is level on the original
AMBROSIA wording, and finds fewer written BIRD questions (51 against 56) with fewer false alarms (6 against 10).
On AmbiQT and BIRD a zero-shot Claude Opus 5.5 prompt scored higher in earlier measurements on samples (94.0 on 300 AmbiQT
questions, 86.5 on the BIRD written questions); those were not rerun.

## Closing the gap on AmbiQT and BIRD: diagnosis and first two runs (2026-12-12)

Same sampled questions as the LLM baselines (`baseline_llm2.items("ambiqt")`, 150 + 150), final model EL10:

| Set | Ours (EL10) | Claude Opus 5.5 | Claude Sonnet 5.5 |
|---|---|---|---|
| AmbiQT held-out, synonymous columns (150, 29 ambiguous) | 80.0 | 87.9 | 83.6 |
| AmbiQT tables (150, 65 ambiguous) | 84.0 | 97.0 | 87.1 |
| AmbiQT both (300) | 82.7 | 94.0 | 85.9 |
| BIRD written (132) | 70.3 | 86.5 | 83.4 |

Error breakdown of EL10 (full sets): most false flags come from word groups read as left open on clear questions
(held-out 105 of 145, AMBROSIA word questions 135 of 208); most misses are "no group read as left open" although a strong
group exists. Simple changes of the score rule (P(open) only, min, geometric mean) do not help on the development sets.

Run ES10 = EL10 recipe + `DUP_STATED=1 DUP_SPLIT=1` (group_read.duplicates): 5,013 'stated' rows for synonym groups (the
original name in the question replaced by one synonym) and 12,376 rows for "the same column stored in a table and its side
table". Result: no overall gain.

| Set | EL10 | ES10 |
|---|---|---|
| Re-split test, 440 | 82.8 | 81.1 |
| Same, 100 sampled | 89.5 | 86.5 |
| AMBROSIA test, original wording | 79.8 | 79.8 |
| ambiqt-dev / heldout / tables (full) | 59.3 / 67.3 / 84.4 | 60.8 / 69.5 / 86.6 |
| AmbiQT sample of 300 | 82.7 | 80.2 |
| BIRD written: recall, false alarms | 51/88, 6/44 | 54/88, 6/44 |

Split-table questions found: 179 -> 229 of 249, false flags on them 80 -> 92. Synonym-table questions unchanged (578 -> 575 of 637).
Not adopted.

Finding: a labelling error in the training rows of table groups. `GR.used_columns` returns the columns a query names, so a
query that only counts rows (`SELECT count(*) FROM players`) "uses no table" and its question became a 'none' row for the
group of that very table: 320 of 3,167 table-group negatives from the AmbiQT train rows and 756 of 9,182 real 'none' rows
for table groups. Probe of EL10: "How many players are there?" with "tables: athletes | competitors ; words: players" gives
P(not involved) = 1.00, while "List the names of all players." gives P(left open) = 1.00.
Fix behind `TAB_FROM=1` (group_read.py): a question is a 'none' row for a table group only if its query does not read the
table (FROM / JOIN). Run EU10 = EL10 recipe + `TAB_FROM=1` is training.

Second observation from the same probe, not yet acted on: the long word list at inference ("words: players / competitors /
women players / ...") lowers P(left open) from 1.00 to 0.31 against a single word; training shows one word.

## Label fix run (EU10) and where the gap to the LLM is (2026-12-12)

EU10 = EL10 recipe + `TAB_FROM=1`. Single run each.

| Set | EL10 | EU10 |
|---|---|---|
| Re-split test, 440 / 100 sampled | 82.8 / 89.5 | 80.4 / 87.2 |
| AMBROSIA test, original wording (3,819) | 79.8 | 80.9 |
| - attachment / scope / vague | 87.8 / 88.8 / 64.1 | 88.4 / 90.3 / 65.2 |
| ambiqt-dev / heldout / tables (full) | 59.3 / 67.3 / 84.4 | 64.8 / 70.0 / 87.7 |
| AmbiQT sample of 300 | 82.7 | 82.7 |
| BIRD written: recall, false alarms | 51/88, 6/44 | 52/88, 7/44 |

Synonym-table questions found 578 -> 596 of 637, split-table 179 -> 197 of 249. Higher on every large set, lower on the two
small ones; three runs of the large encoder (EL, ES, EU) span 80.4 to 82.8 on the 440 questions, so differences of about 2
points there are run-to-run variation.

Same 1,101 sampled questions as the stored zero-shot answers (`route_eval.rows`, separated protocol on AMBROSIA), F1:

| Questions | Ours EL10 | Ours EU10 | Claude Opus 5.5 | Opus unless a structure rule is left open (EU10) |
|---|---|---|---|---|
| AMBROSIA structure (429) | 90.8 | 93.0 | 80.5 | 91.4 (67% sent) |
| AMBROSIA one word, several columns or tables (372) | 65.2 | 68.1 | 94.2 | 90.4 (98% sent) |
| AmbiQT (300) | 82.7 | 82.7 | 94.0 | 93.1 (99% sent) |
| All (1,101) | 80.2 | 82.1 | 88.5 | 91.6 (86% sent) |

Reading: ahead of the LLM by 10 to 12 points on structure, behind by 11 to 26 on word-level ambiguity. Training-data fixes
moved word-level results by 1 to 3 points. The zero-shot Opus number on word questions is 94.2 on this sample and 81.8 on the
"one word" part of the 100-question sample of the re-split test (12 ambiguous questions), so the 100-question sample
understates the LLM there.

## Complete evaluation on full test sets (2026-12-13)

Setup and commands: `EXPERIMENTS.md`. Zero-shot LLM answers by Claude Code subagents (`full_llm.py`, one subagent per context,
no database name in any prompt), IntentRL-4B with vLLM (`full_intentrl.py`), ours = joint_EU10 (DeBERTa-v3-large, label fix).
`python full_llm.py report`.

| Method | AMBROSIA 440 | AMBROSIA 3,819 | AmbiQT columns 1,534 | AmbiQT tables 2,024 | BIRD written 132 |
|---|---|---|---|---|---|
| Ours (EU10) | 80.4 | 80.9 | 70.0 | 87.7 | 70.7 |
| Zero-shot Claude Opus 5.5 | 83.4 | 76.3 | 88.9 | 98.5 | 86.5 |
| Zero-shot Claude Sonnet 5.5 | 61.7 | 49.1 | 91.6 | 81.9 | 83.4 |
| IntentRL-4B | 70.1 | running | 32.6 | running | not run |

AMBROSIA 3,819 by type (ours / Opus / Sonnet): each or shared 90.3 / 70.7 / 31.7; what a condition covers 88.4 / 89.7 / 43.6;
one word, several columns or tables 65.2 / 71.7 / 66.8. On the 440: 91.7 / 74.1 / 44.2; 88.2 / 92.8 / 60.0; 65.5 / 87.8 / 75.5.

Observations:
- The earlier sampled AmbiQT LLM runs (94.0) showed the database name, which names the doubled column; without it Opus is
  88.9 / 98.5 on the full sets, Sonnet 91.6 / 81.9. The leak did not change the conclusion: on AmbiQT the LLMs are ahead.
- On the 100-question pilot Opus was 76.1; on all 440 it is 83.4. The pilot understated Opus.
- BIRD LLM numbers are from the earlier run (questions of one database in one context, database names carry no answer).
- Subagent cost of this evaluation: about 120 subagents, about 22M tokens in total.
- Two subagents wrote answers in a wrong shape: one 440 answer was wrapped into the numbered form by hand from its own value.

Two kinds of groups, EU10, 440 questions: both 80.4; rule groups only 71.3; word groups only 40.2 (one word: 65.5 / 29.6 / 74.0).

## Final comparison: four complete sets, pooled, by type, compute (2026-12-13)

The 440-question re-split is dropped from the main table: 398 of its questions are in AMBROSIA's test split (3,819) and 42
come from AMBROSIA's few-shot split, our development data. BIRD was rerun with the same zero-shot protocol as AmbiQT
(questions of one database share a job, schema once, no database name): Opus 87.2, Sonnet 79.5.

| Method | Parameters | AMBROSIA 3,819 | AmbiQT columns 1,534 | AmbiQT tables 2,024 | BIRD 132 | Pooled 7,509 |
|---|---|---|---|---|---|---|
| Zero-shot Claude Sonnet 5.5 | not public | 49.1 | 91.6 | 81.9 | 79.5 | 67.5 |
| Zero-shot Claude Opus 5.5 | not public | 76.3 | 88.9 | 98.5 | 87.2 | 85.9 |
| IntentRL-4B | 4.0B | 69.9 | 32.6 | 44.9 | 77.7 | 57.9 |
| Ours, DeBERTa-v3-base (EB210, same recipe as EU10) | 184M | 80.2 | 63.7 | 87.4 | 71.1 | 80.8 |
| Ours, DeBERTa-v3-large (EU10) | 435M | 80.9 | 70.0 | 87.7 | 70.7 | 81.9 |

Pooled = F1 over all 7,509 questions together. EB210 = `JOINT_TAG=EB2 JOINT_MODEL=microsoft/deberta-v3-base TAB_FROM=1 QSUFFIX=0.3 READ_EXTRA=.cache/trigpairs_aw.json READ_EXTRA_X=1 python joint.py train 10` (1 h on one GPU).

By ambiguity type (ours large / Opus / Sonnet / IntentRL-4B): each or all (AMBROSIA scope, 1,350) 90.3 / 70.7 / 31.7 / 77.0;
filter scope (AMBROSIA attachment, 978) 88.4 / 89.7 / 43.6 / 67.0; vague word (AMBROSIA vague, 1,491) 65.2 / 71.7 / 66.8 / 64.7;
synonym column (AmbiQT, 1,534) 70.0 / 88.9 / 91.6 / 32.6; synonym table (AmbiQT, 2,024) 87.7 / 98.5 / 81.9 / 44.9.
Unstated cut-off appears only in BIRD (18 questions): ours finds 15, Opus 18, Sonnet 18.

Compute (`flops.py`, forward FLOPs = 2 x non-embedding parameters x tokens; averages over the 7,509 questions): ours reads
about 2,400 tokens per question (one short pair per group; BIRD 6,700): DeBERTa-v3-base 0.41 TFLOPs, DeBERTa-v3-large 1.47;
IntentRL-4B about 960 prompt + 1,230 generated tokens, 16.0 TFLOPs. Claude parameter counts are not public.

Two kinds of groups on AMBROSIA 3,819 (EU10): both 80.9; rule groups only 72.4; word groups only 34.5
(vague word 65.2 / 21.2 / 68.8).

## AIR + Claude Opus 5.5 on BIRD written (132), subagents (2026-12-14)

`air_sub.py opus bird export|report` (same stages and prompts as ext_llm.py; ten questions per prompt; subagents at low
effort). Two Anchor bundles and one Adversary bundle were answered from memory of BIRD instead of the schema in the prompt;
they were set aside and answered again. One query timed out three times (our 5M-step limit), so that reading has no result.

F1 65.2 (P 97.7, R 48.9, clear flagged 2.3%). Found: which one (E) 23/40, combined how (O) 12/30, cut-off (X) 8/18; 1 of 44
clear questions flagged. Same questions: ours large 70.7, ours base 71.1, zero-shot Opus 87.2, zero-shot Sonnet 79.5,
IntentRL-4B 77.7.

AmbiQT columns: Anchor done, first Adversary round stopped: two subagents (54 of 90 jobs) were stopped by Opus 5.5's
safeguards ([reasoning_extraction]). Paused; AIR asks for a step-by-step analysis in every answer.

## Zero-shot Claude Haiku 5.5 on the four complete sets (2026-12-14)

Same protocol as Opus and Sonnet (`full_llm.py`, subagents with model haiku). F1: AMBROSIA 41.9 (P 59.7, R 32.3), AmbiQT
columns 15.1 (R 10.3), AmbiQT tables 5.9 (R 3.2), BIRD 70.6 (P 100, R 54.5); pooled 29.7. By type: each or all 27.1, filter
scope 38.0, vague word 56.0. Haiku rarely calls a question ambiguous; on AmbiQT it almost never treats a synonymous column
or table as a real choice.

## Role head removed: one encoder, one head (2026-12-17)

Question: is the role head (question + schema item -> 10 roles) needed? `ablate_role.py` rescored the stored features, then
both encoders were retrained with the read task only (`NO_ROLE=1`, `run_norole.sh`; tags RL large, RB base; 102,934 read
pairs, 4 epochs; large 80 min on one GPU). Fixed rule at 0.5, one training run each, F1 on the complete sets.

| Model | Training | Word-group score | AMBROSIA | AmbiQT columns | AmbiQT tables | BIRD | Pooled P | Pooled R | Pooled F1 |
|---|---|---|---|---|---|---|---|---|---|
| large | read + role (EU10) | with role head | 80.9 | 70.0 | 87.7 | 70.7 | 78.3 | 85.8 | 81.9 |
| large | read + role (EU10) | role logits set to 0 | 80.3 | 69.8 | 88.3 | 71.1 | 77.1 | 87.3 | 81.8 |
| large | read + role (EU10) | P(ambiguous) and strength | 79.7 | 71.3 | 80.1 | 69.9 | 75.8 | 81.5 | 78.6 |
| large | read + role (EU10) | P(ambiguous) only | 78.8 | 65.1 | 78.3 | 71.4 | 70.8 | 83.7 | 76.7 |
| large | read only (RL10) | no role head | 79.7 | 65.9 | 87.5 | 69.9 | 77.0 | 85.3 | 80.9 |
| base | read + role (EB210) | with role head | 80.2 | 63.7 | 87.4 | 71.1 | 75.7 | 86.5 | 80.8 |
| base | read + role (EB210) | role logits set to 0 | 79.1 | 62.5 | 85.9 | 72.8 | 73.0 | 87.3 | 79.5 |
| base | read only (RB10) | no role head | 80.3 | 63.6 | 85.2 | 73.0 | 75.5 | 85.1 | 80.0 |

Decision: the role task is removed (about 1 F1, within what one training run can move; not tested with more runs). The
released rule for a word group is `unified.word_open`: (P(ambiguous) + min(1 - P(unrelated), entropy of the string evidence
over the members)) / 2, then min with strength. The string evidence (a member or one of its values is named in the question)
needs no model and is worth about 3 F1 (81.8 -> 78.6). Strength matters once the role term is gone (76.7 -> 78.6).
The detector no longer calls `joint.role_scores`; the checkpoints still hold an unused, untrained role layer.

With RL10 on AMBROSIA 3,819: both kinds of groups 79.7; rule groups only 71.2; word groups only 33.0. By type (both / rules /
words): each or all 88.0 / 88.0 / 0.0; filter scope 89.1 / 89.1 / 0.0; vague word 63.1 / 18.4 / 67.8.
RB10: all 80.3, each or all 89.7, filter scope 89.2, vague word 63.1.

Final choice (user, 2026-12-17): keep the released checkpoints EU10 (large) and EB210 (base), trained with both tasks, and
drop the role head at query time only (rows "role logits set to 0" above: pooled F1 81.8 and 79.5). `cli.py` default is EU;
the read-only checkpoints RL10 / RB10 stay local as the ablation. EU10 without the role head on AMBROSIA 3,819: both kinds of
groups 80.3; rule groups only 72.4; word groups only 34.3. By type (both / rules / words): each or all 90.3 / 90.3 / 0.0;
filter scope 88.4 / 88.4 / 0.0; vague word 64.0 / 21.2 / 67.2. The Hugging Face files are unchanged; the model card there
was reduced to the license section.

## Model and training variants (2026-12-17)

One factor at a time on the base encoder, read task only, compared on development sets only (AmbiQT dev 1,439 questions,
AMBROSIA few-shot vague 162, few-shot scope and attachment). `./run_variant.sh <tag> <gpu> [ENV=value ...]` trains and
scores one variant, `python dev_eval.py table` prints the table, `run_round1.sh` is the queue. One run each; the baseline
with another torch seed is the noise reference (pooled F1 61.2 vs 63.9).

| Variant (switch) | AmbiQT dev | vague | scope | attach. | P | R | pooled F1 | AUROC |
|---|---|---|---|---|---|---|---|---|
| baseline (RB10) | 53.6 | 68.0 | 91.1 | 90.9 | 51.4 | 75.6 | 61.2 | 85.4 |
| baseline, other seed (`JOINT_TORCH_SEED=11`) | 57.8 | 64.5 | 91.3 | 95.9 | 51.7 | 83.5 | 63.9 | 87.7 |
| schema + hints in input (`READ_CTX=sch+hint READ_LEN=192`) | 61.4 | 74.5 | 87.8 | 90.7 | 56.8 | 82.1 | 67.1 | 87.3 |
| schema + hints, other seed | 59.5 | 72.1 | 93.1 | 93.3 | 54.6 | 83.3 | 65.9 | 87.9 |
| hints in input (`READ_CTX=hint`) | 54.9 | 74.5 | 92.2 | 88.3 | 51.8 | 78.6 | 62.5 | 86.1 |
| schema in input (`READ_CTX=sch READ_LEN=192`) | 56.0 | 69.7 | 88.9 | 90.9 | 50.7 | 81.2 | 62.4 | 86.4 |
| focal loss (`JOINT_LOSS=focal`) | 57.2 | 68.8 | 91.3 | 89.5 | 55.4 | 76.0 | 64.1 | 86.2 |
| label smoothing (`JOINT_LOSS=ls`) | 55.2 | 70.7 | 91.1 | 88.6 | 51.9 | 78.4 | 62.5 | 86.2 |
| binary loss (`JOINT_LOSS=binary`) | 51.2 | 71.3 | 93.2 | 92.3 | 50.4 | 74.0 | 59.9 | 84.1 |
| R-Drop (`JOINT_RDROP=1`) | 54.6 | 73.9 | 90.0 | 92.1 | 51.9 | 77.7 | 62.2 | 85.7 |
| FGM (`JOINT_FGM=1`) | 56.2 | 67.4 | 90.0 | 94.6 | 55.9 | 73.5 | 63.5 | 85.0 |
| layer-wise LR decay 0.9 (`JOINT_LLRD=0.9`) | 52.5 | 66.0 | 91.4 | 88.3 | 48.7 | 77.7 | 59.9 | 84.2 |
| mean pooling (`JOINT_POOL=mean`) | 53.4 | 71.6 | 90.2 | 93.3 | 48.2 | 82.1 | 60.7 | 85.7 |
| NLI-pretrained DeBERTa-v3-base | 56.6 | 72.3 | 89.8 | 89.5 | 49.0 | 86.7 | 62.6 | 87.5 |
| ModernBERT-base | 52.7 | 61.5 | 91.1 | 87.3 | 49.5 | 74.2 | 59.3 | 82.2 |
| dual tower (`JOINT_ARCH=bi`) | 38.6 | 41.9 | 86.3 | 93.3 | 35.1 | 66.0 | 45.9 | 71.5 |
| late fusion (`JOINT_ARCH=late`) | 33.9 | 35.6 | 82.6 | 92.1 | 43.4 | 45.1 | 44.2 | 68.3 |

Only schema + hints was above the seed gap on both seeds.

Correction (2026-12-18): the first large run of it (then tagged VSL10) did not receive its settings (a shell quoting error:
no `READ_CTX`, lr 2e-5, batch 32). It is a plain read-only large model and is kept as RLb10 (test pooled F1 80.6, RL10 80.9).
The statement "no gain on the large encoder" made on 2026-12-17 is withdrawn; the run is repeated by `run_large_queue.sh`.
Dual tower and late fusion are clearly worse; loss, regularisation and encoder changes are within the seed gap.

## Training-data fixes and schema input on the large model (2026-12-18)

Audit of the read training pairs (group type x label; Unrelated / Clear / Ambiguous): word groups, columns 7,969 / 4,380 / 1,022;
word groups, tables 937 / 1,572 / 466; synonym columns 5,738 / 0 / 5,813; synonym tables 3,431 / 0 / 3,461. Synonym groups have no
Clear rows, so "related synonym group" predicts Ambiguous by type alone.

Two fixes, no new LLM calls: `DUP_STATED=1` (a Clear row for the member-specific wording of each synonym question) and `REWRITE_VAR=1`
(two more stored rewrites per question as Ambiguous word-group rows). 110,343 read pairs instead of 102,934.

Dev (base, read only; pooled F1): baseline 61.2 / 63.9 (two seeds); stated rows 61.4; values in input 57.9; values + stated 62.0;
hints + stated 61.5; stated + more rewrites 63.4. All within seed noise.

Test, large, one run each (F1 on the ambiguous class; pooled over 7,509 questions). All runs lr 1e-5, read batch 16; settings were
checked in the process environment.

| Run | Change | AMBROSIA | AmbiQT columns | AmbiQT tables | BIRD | Pooled P | Pooled R | Pooled F1 |
|---|---|---|---|---|---|---|---|---|
| RL10 | read only | 79.7 | 65.9 | 87.5 | 69.9 | 77.0 | 85.3 | 80.9 |
| VSL10 | read only, schema + hints in the input (`READ_CTX=sch+hint READ_LEN=192`) | 79.2 | 63.6 | 88.3 | 71.3 | 75.4 | 86.4 | 80.6 |
| RV10 | read only, both data fixes | 80.5 | 62.5 | 83.6 | 73.8 | 73.9 | 85.6 | 79.3 |
| EU10 | read + role (released) | 80.3 | 69.8 | 88.3 | 71.1 | 77.1 | 87.3 | 81.8 |
| EV10 | read + role, both data fixes | 79.9 | 63.9 | 84.3 | 71.6 | 73.4 | 86.6 | 79.5 |
| zero-shot Opus | | 76.3 | 88.9 | 98.5 | 87.2 | 81.3 | 91.0 | 85.9 |

Neither change is adopted. Schema + hints: pooled 80.6 vs 80.9, AmbiQT columns precision 57.0 -> 50.4. Data fixes: pooled -1.6 (read
only) and -2.3 (read + role); the loss is precision on AmbiQT (columns 59.1 -> 52.3, tables 84.4 -> 78.5 with the role task). The
released checkpoints stay EU10 and EB210.

## Member descriptions as offline enrichment (`member_desc.py`, `READ_CTX=desc`, 2026-12-18) — not adopted

Offline, one job per database: an LLM (Claude Sonnet 5.5 subagents) sees the schema with stored values, never a question and
never the database name, and writes one sentence of at most 15 words for every member of an exclusive group. 451 databases
(140 training, 36 dev, 275 test), 8,820 members described, 6 missing; about 2.0M subagent tokens in total (about 4.4k per
database). The sentences are appended to the group text in training and at inference:
`columns: pets . type | pets . kind ; meaning: type: Species of the pet, such as cat or dog; same as kind. | kind: ...`
A training group built from synonymous names carries the sentence of its original column for every member.

    python member_desc.py export all && python member_desc.py export test     # jobs -> .cache/llm_jobs/member_desc1
    python member_desc.py ingest                                              # -> .cache/member_desc1.json
    ./run_desc_dev.sh; ./run_desc_dev2.sh                                     # dev, base
    ./run_desc_large_train.sh; ./run_desc_large_eval.sh                       # test, large

Dev (base, read only). "Stated" = `DUP_STATED=1`, Clear rows for the member-specific wording of synonym questions.

| Run | AmbiQT dev | vague | pooled P | pooled R | pooled F1 | flags on 302 disambiguated clear |
|---|---|---|---|---|---|---|
| RB10 / RBs10 (baseline, two seeds) | 53.6 / 57.8 | 68.0 / 64.5 | 51.4 / 51.7 | 75.6 / 83.5 | 61.2 / 63.9 | 115 / 118 |
| VD10 descriptions | 51.8 | 72.1 | 48.8 | 77.4 | 59.8 | 186 |
| VDH10 descriptions + hints | 51.0 | 65.9 | 48.3 | 74.4 | 58.6 | 171 |
| VDS10 descriptions + stated | 61.8 | 68.8 | 59.8 | 77.4 | 67.5 | 51 |
| VDSV10 descriptions + stated + more rewrites | 56.5 | 72.1 | 55.2 | 75.6 | 63.8 | 80 |

Descriptions alone amplify the shortcut "same sentence for both members = Ambiguous" (synonym groups have no Clear rows);
with the stated rows the false flags on disambiguated questions fall from 115 to 51.

Test, large, one run each (settings checked in the process environment; every word group of the test databases carried
its sentences):

| Run | AMBROSIA | AmbiQT columns | AmbiQT tables | BIRD | Pooled P | Pooled R | Pooled F1 |
|---|---|---|---|---|---|---|---|
| RL10 read only | 79.7 | 65.9 | 87.5 | 69.9 | 77.0 | 85.3 | 80.9 |
| RD10 read only + descriptions + stated | 79.3 | 64.7 | 87.7 | 69.0 | 75.7 | 86.1 | 80.6 |
| EU10 read + role (released) | 80.3 | 69.8 | 88.3 | 71.1 | 77.1 | 87.3 | 81.8 |
| ED10 read + role + descriptions + stated | 79.9 | 61.7 | 86.7 | 75.9 | 74.5 | 87.3 | 80.4 |

AmbiQT columns, flags per question kind (EU10 -> ED10): disambiguated clear 46 -> 23 of 224, original ambiguous 191 -> 173 of
224, original clear 86 -> 141 of 1,086. The intended error class is halved, but new false flags appear on original questions
(for example "How many cartoons did each director create?" on `cartoon.directed_by` / `cartoon.written_by`), and the table-split
clear questions rise from 69 to 145 of 741. BIRD precision rises to 96.5. Net pooled F1 is lower; the released checkpoints stay.

Second use of the descriptions, no retraining (2026-12-18): a question word that occurs in exactly one member's description
counts as naming that member (added to the string evidence of the released rule, EU10 features). Dev: AmbiQT dev 62.5 -> 64.7,
AMBROSIA vague 72.2 -> 69.6. Test, one check of the fixed rule: AMBROSIA vague 64.0 -> 64.2, AmbiQT columns 69.8 -> 71.6,
AmbiQT tables 88.3 -> 86.7 (30 true flags lost). No net gain; not adopted.

## Coverage by SQL pattern, and the released model with the gap rules on (2026-12-19)

The 296 ambiguous questions written by Opus for 33 databases (`site_coverage.py`, sets bird / fresh / pilot; the writer never
saw our groups) were each labelled with the SQL pattern in which their interpretations differ (labels by the assistant, a
model; `.cache/coverage_sql_pattern.json`). Covered = matched to one of our groups in the stored matching rounds, which
include the gap rules (`TRIG_GAPS=1`).

| SQL pattern | covered |
|---|---|
| Column (a different column) | 50/59 |
| Table (the same thing stored in two tables) | 26/32 |
| Join path or direction | 10/12 |
| Value set (which values of a category column a word covers) | 0/8 |
| AND or OR (INTERSECT or UNION) | 15/19 |
| Condition grouping (A AND (B OR C)) | 8/8 |
| Quantifier (any or every, same row or any row) | 2/6 |
| Threshold (WHERE col > :n) | 33/41 |
| Top-k (threshold or LIMIT, top one or top few) | 32/36 |
| Distinct (COUNT(*) or COUNT(DISTINCT)) | 28/36 |
| Aggregation level (pooled or per group) | 12/15 |
| Aggregate function (SUM, AVG, MAX or the list) | 1/4 |
| Stored or computed | 8/15 |
| Latest or all rows | 2/4 |
| Outer join | 0/1 |
| All | 227/296 = 77% (bird 64/88, fresh 66/88, pilot 97/120) |

Released checkpoint EU10 with `TRIG_GAPS=1` (`./run_gaps_eval.sh`, tag EUg, no training; the gap rules are off by default):

| | AMBROSIA | AmbiQT columns | AmbiQT tables | BIRD | pooled P / R / F1 |
|---|---|---|---|---|---|
| EU10 | 80.3 | 69.8 | 88.3 | 71.1 (P 86.9, R 60.2) | 77.1 / 87.3 / 81.8 |
| EU10 + gap rules | 80.3 | 69.0 | 87.6 | 74.2 (P 83.1, R 67.0) | 76.1 / 87.9 / 81.6 |

Dev pooled 68.2 -> 66.8 (AmbiQT dev 62.5 -> 60.4, scope 89.1 -> 91.4). BIRD gains 3.1, AmbiQT loses 0.7 to 0.8 through false
flags of "pooled or per group"; pooled F1 is unchanged within 0.2. Numbered interpretations in the model input
(`GROUP_FMT=num`, VF10, base, dev): pooled 60.3 against 61.2 / 63.9, no difference.

## Where AmbiQT columns are lost, and a tag for groups whose members hold the same data (2026-12-19)

All on the development sets (AmbiQT dev 1,439 questions: 302 ambiguous, 302 disambiguated, 835 original clear; AMBROSIA
few-shot vague 162). No test set was used for any choice below.

Errors of the released model (EU10) on AmbiQT dev, fixed rule: 242 found, 230 false flags, 60 misses (F1 62.5).
- False flags, disambiguated questions (114): the doubled pair itself 78, at a score of 0.51 to 0.56 (one member is named
  and the model still gives P(ambiguous) near 1); another word group that holds one of the pair ("title" is named, the group
  `nation | localname` fires) about 25; rule groups 12.
- False flags, original clear questions (116): word groups of the original schema (`maker | fullname`, `name | localname`,
  `continent | region`) and the pair on questions that do not use the column 76; rule groups 40 ("population" in several
  tables 12, join path 12, best group 12).
- Misses (60): no group for the pair 18 (the LLM step did not propose it); the pair read as Unrelated or Clear 42, mostly
  questions that give only a stored value ("United Airlines flights") or that use a word equal to one synonym ("type of pet"
  with `type | kind`; AmbiQT labels these ambiguous).

Decision-rule variants computed from the stored features (one-off scripts, not kept), AmbiQT dev / AMBROSIA dev F1:
released 62.5 / 72.2; one named member settles the group 61.9 / 72.1; a member named in an overlapping group settles 57.9 / 66.7;
a stored value held by two members opens the group 64.8 / 72.2; full-name match only 62.3 / 73.7. Each rule trades false flags
for misses one for one. Not adopted.
Upper bound with a perfect linker (a word group may fire only if the gold SQL uses a member): 65.6. Better schema linking is
not where the points are.
Zero-shot Opus on the test set of the same kind: P 80.0, R 100.0. It flags every question that touches a doubled column and
almost no question on the natural groups of the schema.

Diagnosis: the training data holds two labelling conventions and the group text does not say which one applies.
Duplicate-type groups (AmbiQT train, two names for one column): a natural question that uses the column is Ambiguous.
Word groups of a real schema: a natural Spider question that uses one member is Clear. The data tells them apart: the two
names of a duplicate hold the same values in every row.

`group_read.same_data` (no LLM): columns of one table that are equal in every row (at least two different values; integers
that never repeat need 20 rows, because an id and a reference of a tiny table are equal by chance), or tables with the same
content. `READ_CTX=rel` writes ` ; data: same` or ` ; data: different` right after the members, in training and in the
detector. Check: the injected pair is found in 15 of 15 AmbiQT dev databases and 27 of 30 held-out ones; no group of the 21
AMBROSIA dev databases is tagged. `DUP_RULE=1` adds every such column pair that the LLM step missed as a group.
`DUP_HARD=k`: k more Unrelated rows per duplicate-type row, from questions that read the same table and not the column.

Base encoder, read task only, `./run_rel_dev.sh`, `./run_rel_dev2.sh` (F1; pooled P / R / F1 / AUROC):

| Run | AmbiQT dev | vague | scope | attachment | pooled |
|---|---|---|---|---|---|
| RB10 (released recipe) | 53.6 | 68.0 | 91.1 | 90.9 | 51.4 / 75.6 / 61.2 / 85.4 |
| VRELn10 = RB + tag, rule on | 53.3 | 74.7 | 93.2 | 87.2 | 44.5 / 91.2 / 59.8 / 89.9 |
| RBs10 = RB + `DUP_STATED=1` | 57.8 | 64.5 | 91.3 | 95.9 | 51.7 / 83.5 / 63.9 / 87.7 |
| VREL10 = RBs + tag, rule on | 58.8 | 75.0 | 92.0 | 85.4 | 51.7 / 87.0 / 64.8 / 89.2 |
| VREL10, rule off | 60.5 | | | | |
| VRELh10 = VREL + `DUP_HARD=2`, rule on | 60.8 | 72.1 | 91.4 | 88.9 | 59.6 / 77.4 / 67.3 / 87.3 |
| VHN10 = RBs + `trigpairs_awh.json` | 53.9 | 72.2 | 92.2 | 90.9 | 50.2 / 79.5 / 61.6 / 87.4 |

Flags on AmbiQT dev by source (ambiguous found through the pair / original clear flagged through the pair / disambiguated
flagged through the pair): RBs10 233 / 93 / 77; VREL10 rule off 244 / 118 / 11; VREL10 rule on 254 / 175 / 14;
VRELh10 202 / 42 / 10.
- The tag removes the false flags on disambiguated questions (77 -> 11) and raises AUROC on AmbiQT dev (84.7 -> 87.2 with
  stated rows, 80.4 -> 88.6 without).
- With the tag the pair fires on more clear questions that read the same table; the pairs added by the rule have no word
  list and cost 46 false flags for 10 detections.
- Hard Unrelated rows cut these (175 -> 42) and also 52 detections; pooled F1 is the highest of the base runs (67.3), AUROC
  is not higher. The gain at the fixed rule is partly a shift of the operating point.

`trigger_hard.py` (rule groups, no LLM): 3,751 new Clear rows from real Spider-train questions whose SQL has the pattern of
a rule group and reads its elements (pooled or per group 339, best group 415, rows or distinct 888, two named values 1,236,
one name in several tables 1,019). Reason: in `trigpairs_aw.json` "pooled or per group" has 68 Ambiguous rows with an average
word and 20 real rows with AVG in the SQL. Run VHN10: rule false flags on original clear AmbiQT dev questions 29 -> 28,
pooled 63.9 -> 61.6. Not adopted.

Edge of the fixed rule, noted and not changed: a word group read as Clear with certainty (P(ambiguous) 0, P(unrelated) 0, no
member named) scores exactly 0.5 and is flagged. EU10 on the dev sets: 7 clear and 3 ambiguous questions are flagged this way.
`amb_score.mention` misses a one-word column name of 10 or more letters when the question has its plural ("facilities"):
with the fix AMBROSIA dev 72.2 -> 73.7, AmbiQT dev unchanged. Not changed in the released detector.

Large runs `./run_rel_large.sh`: ELR10 = EU recipe + `READ_CTX=rel DUP_STATED=1`, ELRh10 = ELR + `DUP_HARD=2`.

Large encoder, dev sets (one run each; `nr` = identical-column rule off):

| tag | AmbiQT dev | vague | scope | attachment | pooled P | R | F1 | AUROC |
|---|---|---|---|---|---|---|---|---|
| EU10 (released) | 62.5 | 72.2 | 89.1 | 93.3 | 57.9 | 83.0 | 68.2 | 90.2 |
| ELR10 | 61.7 | 65.9 | 89.3 | 93.5 | 57.9 | 80.0 | 67.2 | 88.5 |
| ELR10nr | 62.7 | 65.9 | 89.3 | 96.0 | 60.5 | 78.4 | 68.3 | 88.4 |
| ELRh10 | 56.3 | 72.3 | 90.9 | 97.3 | 58.1 | 72.6 | 64.5 | 83.8 |
| ELRh10nr | 54.9 | 72.3 | 90.9 | 97.3 | 57.9 | 70.7 | 63.7 | 83.3 |

Not adopted. On the large encoder the tag moves errors and does not remove them. AmbiQT dev, EU10 -> ELR10nr: false flags on
disambiguated questions 114 -> 55, false flags on original clear questions 116 -> 140 (53 through the pair group alone), ambiguous
found 242 -> 227, AUROC 87.9 -> 85.9. The hard Unrelated rows lose 57 detections through the pair group (185 -> 128) for 33
fewer false flags and lower the AUROC to 77.4. The gain of 2 to 3 points seen with the base encoder did not carry over, as
with earlier base-only gains. The released checkpoint stays EU10.

Final check on three test sets with the identical-column rule on (P / R / F1; pooled over these three sets). The rule-on
BIRD features were stopped: `same_data` checks every column pair of a table one query at a time, and one wide BIRD table
(about 70 columns) took more than 15 minutes, so the rule as written does not scale to wide tables.

| tag | AMBROSIA | AmbiQT columns | AmbiQT tables | pooled (3 sets) |
|---|---|---|---|---|
| EU10 | 75.5 / 85.6 / 80.3 | 59.1 / 85.3 / 69.8 | 84.4 / 92.6 / 88.3 | 76.8 / 88.3 / 82.2 |
| ELR10 | 76.4 / 83.0 / 79.6 | 56.3 / 83.9 / 67.4 | 80.4 / 82.7 / 81.5 | 75.2 / 83.0 / 78.9 |
| ELRh10 | 77.6 / 81.4 / 79.4 | 53.0 / 81.7 / 64.3 | 79.4 / 85.4 / 82.3 | 74.9 / 83.0 / 78.7 |

With the rule off, all four test sets (`pr_table.py`, P / R / F1):

| tag | AMBROSIA | AmbiQT columns | AmbiQT tables | BIRD | pooled |
|---|---|---|---|---|---|
| EU10 | 75.5 / 85.6 / 80.3 | 59.1 / 85.3 / 69.8 | 84.4 / 92.6 / 88.3 | 86.9 / 60.2 / 71.1 | 77.1 / 87.3 / 81.8 |
| ELR10nr | 77.1 / 82.9 / 79.9 | 56.5 / 83.9 / 67.5 | 80.4 / 82.7 / 81.5 | 93.5 / 65.9 / 77.3 | 76.0 / 82.3 / 79.0 |
| ELRh10nr | 78.0 / 81.4 / 79.7 | 52.9 / 81.2 / 64.1 | 79.4 / 85.4 / 82.3 | 85.0 / 58.0 / 68.9 | 75.3 / 82.0 / 78.5 |
| zero-shot Opus | 69.8 / 84.1 / 76.3 | 80.0 / 100.0 / 88.9 | 98.1 / 99.0 / 98.5 | 100.0 / 77.3 / 87.2 | 81.3 / 91.0 / 85.9 |
| zero-shot Sonnet | 60.6 / 41.3 / 49.1 | 86.2 / 97.8 / 91.6 | 96.3 / 71.2 / 81.9 | 100.0 / 65.9 / 79.5 | 79.0 / 58.9 / 67.5 |

Worse than EU10 on the three large sets, most on AmbiQT tables (recall 92.6 -> 82.7). BIRD has 132 questions (ELR10nr finds 58 of 88 against 53). Every large run with `DUP_STATED=1` so far lost
AmbiQT tables on the test set (EV10 84.3, RV10 83.6, ELR10 81.5 against 88.3), and the dev sets do not show it because they
hold no table duplicates.

### Separate thresholds for word groups and rule groups: better on dev, worse on test (2026-12-19, free)

Scratch scripts `thr.py`, `thr3.py`, `thr_test.py` on stored features of EU10. Grid 0.5 to 0.95 for each of the two thresholds.

| EU10 | AmbiQT dev | vague | scope | attachment | pooled dev F1 |
|---|---|---|---|---|---|
| word 0.5, rule 0.5 (released) | 62.5 | 72.2 | 89.1 | 93.3 | 68.2 |
| word 0.75, rule 0.95 (best on pooled dev) | 66.2 | 74.4 | 90.0 | 95.9 | 72.3 |

One check on the test sets (P / R / F1):

| EU10 | AMBROSIA | AmbiQT columns | AmbiQT tables | BIRD | pooled |
|---|---|---|---|---|---|
| word 0.5, rule 0.5 | 75.5 / 85.6 / 80.3 | 59.1 / 85.3 / 69.8 | 84.4 / 92.6 / 88.3 | 86.9 / 60.2 / 71.1 | 77.1 / 87.3 / 81.8 |
| word 0.75, rule 0.95 | 81.6 / 80.3 / 81.0 | 71.6 / 79.9 / 75.5 | 87.0 / 69.2 / 77.1 | 93.0 / 45.5 / 61.1 | 82.4 / 74.8 / 78.4 |

Not adopted: pooled test F1 falls 3.4. The dev sets hold AmbiQT synonymous columns and AMBROSIA only. They hold no table
duplicates (2 ambiguous dev questions are found through a table group) and no BIRD-like questions, and these are the two test
sets that lose recall. A threshold cannot be chosen on the present dev sets. One factor at a time on dev (columns, tables or
rules threshold alone) moves pooled dev F1 by at most 1.8, within run-to-run noise.

### One checkpoint from the mean of several (`soup.py`, `run_soup.sh`, 2026-12-19, free)

Mean of the weights of large checkpoints that share the released input format. No training, one checkpoint as output.

| tag | mean of | AmbiQT dev | vague | scope | attachment | pooled dev F1 | AUROC |
|---|---|---|---|---|---|---|---|
| EU10 | - | 62.5 | 72.2 | 89.1 | 93.3 | 68.2 | 90.2 |
| SA10 | EU10, EL10 | 59.9 | 71.0 | 93.2 | 93.3 | 66.3 | 90.4 |
| SB10 | EU10, EL10, RL10 | 52.7 | 71.3 | 95.0 | 87.2 | 60.8 | 85.3 |
| SC10 | EU10, EL10, RL10, ES10 | 57.9 | 68.8 | 80.5 | 78.9 | 62.7 | 82.3 |
| SD10 | EU10, EL10, RL10, ES10, EV10, RV10 | 56.4 | 71.7 | 91.3 | 83.8 | 63.6 | 83.8 |

Not adopted. The mean of two keeps the AUROC and gains nothing. The mean of three or more loses 5 to 8 points of AUROC, so
separately fine-tuned runs of this recipe do not end close enough to be averaged. The averaged checkpoints were deleted.

### Errors against zero-shot Opus, per test set (2026-12-19, `budget.py`, `tab.py`, counts only)

| Test set | questions | ambiguous | EU10 false flags | EU10 misses | Opus false flags | Opus misses | EU10 errors minus Opus errors |
|---|---|---|---|---|---|---|---|
| AMBROSIA | 3,819 | 1,149 | 319 | 165 | 418 | 183 | -117 |
| AmbiQT columns | 1,534 | 224 | 132 | 33 | 56 | 0 | +109 |
| AmbiQT tables | 2,024 | 886 | 151 | 66 | 17 | 9 | +191 |
| BIRD | 132 | 88 | 8 | 35 | 0 | 20 | +23 |

AmbiQT tables is the largest part of the pooled gap, not AmbiQT columns. By benchmark kind, EU10: synonymous tables 26 of 637
ambiguous missed and 82 of 397 clear flagged; split tables 40 of 249 missed and 69 of 741 clear flagged. Opus: 0 and 12; 9 and 5.
On every set EU10 flags 9 to 21% of the clear questions (AMBROSIA 12%, AmbiQT columns 10%, synonymous tables 21%, split tables 9%,
BIRD 18%). Opus flags 1 to 4% of the clear AmbiQT questions, none on BIRD and 16% on AMBROSIA.

## Stored or computed: two rule kinds written and counted (`triggers.stored_triggers`, `TRIG_STORED=1`, 2026-12-19) — not continued

SQL pattern: SELECT a stored column, or an expression over other columns or rows. Written from the four uncovered questions of
the pilot and fresh written sets (BIRD questions were not used for the design).
- stored total: a column whose name has total / sum / balance / average, in a table whose detail rows hold a quantity
  (interpretations: read it | compute it from the detail rows; probe `group_probes.p_stored`).
- unit value next to a quantity in one table (`unitprice`, `quantity`): the value as stored | value times quantity
  (probe `p_times`: SUM(u) against SUM(u * q)).

| Databases | with a group | groups | probe: interpretations differ |
|---|---|---|---|
| 140 Spider training databases | 3 | 5 | 4 |
| 26 databases of the pilot and fresh written sets | 2 | 2 | 2 |
| 11 BIRD dev databases | 0 | 0 | 0 |
| 21 AMBROSIA dev databases | 1 | 1 | 1 |

The two groups on the written sets are the two questions the rules were modelled on ("How much money is in account 1?",
"What is the total cost of materials?"). No BIRD database gets a group and three training databases are too few to write
training questions for. No LLM batch was run. The other uncovered questions of this pattern need an expression that the
schema does not announce (percentage times population, a margin from revenue and expenses). The rules stay in the code, off.

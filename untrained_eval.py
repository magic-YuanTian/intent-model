"""Our pipeline with the original (not fine-tuned) DeBERTa-v3: pretrained encoder, randomly initialised heads.
Same groups, same rule at 0.5, every test question.  env JOINT_TAG (e.g. UL / UB) and JOINT_MODEL choose the encoder.
    JOINT_TAG=UL JOINT_MODEL=microsoft/deberta-v3-large python untrained_eval.py
"""
import pickle, time, torch
import joint as J
from vector_index import CACHE

p = J.path(10)
if not p.exists():
    torch.manual_seed(10)
    torch.save(J.Net().state_dict(), p)                  # no training step: original encoder, untrained heads
t0 = time.time()
import detector_eval as DE, precise_compare as PC, detector as D, bird_eval as BE
for s in ("ambrosia-test", "ambiqt-heldout", "ambiqt-tables"):
    DE.feats(s); print(s, f"{time.time() - t0:.0f}s", flush=True)
PC.test_feats(); print("scope/attachment", f"{time.time() - t0:.0f}s", flush=True)
out = CACHE / f"bird_feats_{DE.TAG}.pkl"
if not out.exists():
    R = BE.rows(); F = {}
    for db in sorted({r["db"] for r in R}):
        qs = sorted({r["q"] for r in R if r["db"] == db})
        F.update({(db, q): f for q, f in zip(qs, D.Detector(db).features(qs))})
    pickle.dump(F, open(out, "wb"))
print("bird", f"{time.time() - t0:.0f}s", flush=True)

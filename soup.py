"""One checkpoint from several: the mean of the weights of checkpoints fine-tuned from the same encoder with the same input format.
    python soup.py <new tag> <tag> <tag> ...     -> .cache/joint_<new tag>10.pt   (no training, no GPU)"""
import sys, torch
from vector_index import CACHE

new, tags = sys.argv[1], sys.argv[2:]
S = [torch.load(CACHE / f"joint_{t}10.pt", map_location="cpu") for t in tags]
assert all(s.keys() == S[0].keys() for s in S), "different parameter names"
out = {k: (sum(s[k].float() for s in S) / len(S)).to(v.dtype) if v.is_floating_point() else v for k, v in S[0].items()}
torch.save(out, CACHE / f"joint_{new}10.pt")
print(new, "= mean of", tags, len(out), "tensors")

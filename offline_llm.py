"""Offline LLM work without an API: jobs are files, a Claude Code subagent answers them.

    export(task, {job_id: prompt})   writes .cache/llm_jobs/<task>/<job_id>.in.json   ({"id", "prompt"})
    a subagent reads each *.in.json and writes its JSON answer to <job_id>.out.json   (see the
                                     offline-llm skill, .claude/skills/offline-llm/SKILL.md)
    collect(task)                    {job_id: parsed answer} for every valid *.out.json

    python offline_llm.py status <task>      # jobs done / pending, and the pending file paths
    python offline_llm.py bundle <task> [n]  # pack pending jobs n per file; prints the bundle paths
"""
from __future__ import annotations

import json
import sys

from vector_index import CACHE

ROOT = CACHE / "llm_jobs"


def export(task: str, jobs: dict[str, str]) -> int:
    d = ROOT / task
    d.mkdir(parents=True, exist_ok=True)
    n = 0
    for k, prompt in jobs.items():
        p = d / f"{k}.in.json"
        if not p.exists():
            json.dump({"id": k, "prompt": prompt}, open(p, "w"), indent=1)
            n += 1
    return n


def pending(task: str) -> list[str]:
    d = ROOT / task
    return sorted(str(p) for p in d.glob("*.in.json") if not (d / p.name.replace(".in.json", ".out.json")).exists())


def bundle(task: str, size: int = 6) -> list[str]:
    """Pack the pending jobs into files of `size` jobs (fewer subagent turns = far fewer tokens).
    A bundle is {"jobs": [{"id", "prompt"}]}; its answer file is {"answers": {id: <JSON answer>}}.
    Returns the bundle paths; unbundle() turns answered bundles into ordinary .out.json files."""
    d = ROOT / task / "bundles"
    d.mkdir(parents=True, exist_ok=True)
    for p in d.glob("*.in.json"):
        if not (d / p.name.replace(".in.json", ".out.json")).exists():
            p.unlink()                                  # stale, unanswered bundles are rebuilt
    todo = pending(task)
    start = len(list(d.glob("*.in.json")))
    out = []
    for i in range(0, len(todo), size):
        p = d / f"bundle_{start + i // size:03d}.in.json"
        json.dump({"jobs": [json.load(open(q)) for q in todo[i:i + size]]}, open(p, "w"), indent=1)
        out.append(str(p))
    return out


def unbundle(task: str) -> int:
    d, n = ROOT / task, 0
    for p in sorted((d / "bundles").glob("*.out.json")):
        try:
            for k, v in json.load(open(p)).get("answers", {}).items():
                if (d / f"{k}.in.json").exists() and not (d / f"{k}.out.json").exists():
                    json.dump(v, open(d / f"{k}.out.json", "w"))
                    n += 1
        except Exception as e:
            print("unreadable bundle answer:", p.name, type(e).__name__, file=sys.stderr)
    return n


def collect(task: str) -> dict[str, dict]:
    unbundle(task)
    out = {}
    for p in sorted((ROOT / task).glob("*.out.json")):
        try:
            out[p.name[:-len(".out.json")]] = json.load(open(p))
        except Exception as e:
            print("unreadable answer:", p.name, type(e).__name__, file=sys.stderr)
    return out


if __name__ == "__main__":
    task = sys.argv[2]
    if sys.argv[1] == "bundle":
        print("\n".join(bundle(task, int(sys.argv[3]) if len(sys.argv) > 3 else 6)))
        sys.exit()
    todo = pending(task)
    total = len(list((ROOT / task).glob("*.in.json")))
    size = sum(len(open(p).read()) for p in todo)
    print(f"{task}: {total - len(todo)}/{total} done, {len(todo)} pending, {size // 4000}k tokens of prompts pending (approx.)")
    for p in todo:
        print(p)

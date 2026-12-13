"""Spawn jobs on the deployed app (``modal deploy modal_app/baseline.py`` first).

    python -m modal_app.launch smoke_rollout [--max-tokens 2048]
    python -m modal_app.launch smoke_trainer
    python -m modal_app.launch train --run NAME --steps N [--max-tokens T] [--sync-test] [--crash-after K] [--no-evals]
                                     [--no-wandb] [--no-export] [--no-state]
    # refactor smoke test (no W&B, no checkpoint export, no 20 GB state save):
    python -m modal_app.launch train --run smoke-loop --steps 2 --no-wandb --no-export --no-state
    python -m modal_app.launch evaluate --run NAME --step K
    python -m modal_app.launch wait CALL_ID

Spawned calls keep running after this script exits.
"""

from __future__ import annotations

import argparse
import json
import subprocess

import modal

from modal_app.baseline import APP_NAME


def git_sha() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "ssgrpo", "modal_app"], capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fn", choices=["smoke_rollout", "smoke_trainer", "train", "evaluate", "drift", "wait"])
    ap.add_argument("call_id", nargs="?")
    ap.add_argument("--run")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--step", type=int)
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--sync-test", action="store_true")
    ap.add_argument("--crash-after", type=int)
    ap.add_argument("--no-evals", action="store_true")
    ap.add_argument("--resume-every", type=int)
    ap.add_argument("--no-wandb", action="store_true", help="metrics.jsonl only")
    ap.add_argument("--no-export", action="store_true", help="no checkpoint exports (and so no evals)")
    ap.add_argument("--no-state", action="store_true", help="never save resume state")
    ap.add_argument("--block", action="store_true", help="wait for the result")
    a = ap.parse_args()

    if a.fn == "wait":
        print(json.dumps(modal.FunctionCall.from_id(a.call_id).get(), indent=2, default=str))
        return

    kw = {}
    if a.fn == "train":
        kw = {"run": a.run, "steps": a.steps, "git_sha": git_sha()}
        if a.max_tokens:
            kw["max_tokens"] = a.max_tokens
        if a.lr:
            kw["lr"] = a.lr
        if a.sync_test:
            kw["sync_test"] = True
        if a.crash_after:
            kw["crash_after"] = a.crash_after
        if a.no_evals:
            kw["run_evals"] = False
        if a.steps and a.steps < 25:
            kw["export_steps"] = (0,)
            kw["resume_every"] = 1
        if a.resume_every:
            kw["resume_every"] = a.resume_every
        if a.no_wandb:
            kw["use_wandb"] = False
        if a.no_export:
            kw["export_steps"] = ()
        if a.no_state:
            kw["resume_every"] = 0
    elif a.fn == "smoke_rollout" and a.max_tokens:
        kw = {"max_tokens": a.max_tokens}
    elif a.fn == "evaluate":
        kw = {"run": a.run, "step": a.step}
    elif a.fn == "drift":
        kw = {"run": a.run}
    kw = {k: v for k, v in kw.items() if v is not None}

    fn = modal.Function.from_name(APP_NAME, a.fn)
    call = fn.spawn(**kw)
    print(f"spawned {a.fn}({kw}) -> call_id={call.object_id}")
    if a.block:
        print(json.dumps(call.get(), indent=2, default=str))


if __name__ == "__main__":
    main()

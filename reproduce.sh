#!/usr/bin/env bash
# One command to reproduce the project's results.
#
#   ./reproduce.sh                 Recompute every number and figure from the committed run
#                                  outputs in results/. No GPU, no accounts. A few minutes.
#   ./reproduce.sh check           The same, then fail if any recomputed number differs from the
#                                  committed analysis/out/*.json by more than rounding.
#   ./reproduce.sh gpu list        List the GPU experiments behind results/, with the command for
#                                  each and what it cost us where we recorded it.
#   ./reproduce.sh gpu NAME        Launch one of them on YOUR Modal account. Shows the command and
#                                  asks before it spends anything. Add --yes to skip the question.
#
# Environment: PYTHON=<interpreter> picks the Python (>= 3.11) used to create .venv.
# More in README.md, "Reproducing the results".
set -euo pipefail
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
SELF="$SELF_DIR/$(basename -- "$0")"
cd "$SELF_DIR"

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
die() { printf 'reproduce.sh: %s\n' "$*" >&2; exit 1; }

# ------------------------------------------------------------------ environment
py_ok() { "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1; }

find_python() {
  if [ -n "${PYTHON:-}" ]; then
    py_ok "$PYTHON" || return 1
    echo "$PYTHON"; return 0
  fi
  local p
  for p in python3.12 python3.11 python3.13 python3; do
    if command -v "$p" >/dev/null 2>&1 && py_ok "$p"; then echo "$p"; return 0; fi
  done
  return 1
}

setup() {
  # (Re)create .venv when it is missing, broken, or built with a Python older than 3.11.
  if [ ! -x .venv/bin/python ] || ! py_ok .venv/bin/python; then
    local pybin
    pybin="$(find_python)" || die "need Python >= 3.11 (set PYTHON=/path/to/python)"
    say "Creating .venv with $pybin"
    "$pybin" -m venv --clear .venv
  fi
  # Install only when the package or one of its dependencies is missing.
  if ! .venv/bin/python -c 'import ssgrpo, modal, scipy, matplotlib, pytest, math_verify' 2>/dev/null; then
    say "Installing the package and its dependencies"
    .venv/bin/python -m pip install -q --upgrade pip
    .venv/bin/python -m pip install -q -c constraints.txt -e ".[dev]"
  fi
}

py() { PYTHONPATH=. .venv/bin/python "$@"; }

# ------------------------------------------------------------------ analysis (no GPU)
POWER_SKIPPED=0

analysis() {
  setup

  say "Tests (fast set)"
  py -m pytest tests/ -q -m "not slow"

  say "RQ1: rollout speed"
  py analysis/rq1_phases.py      # baseline rollouts: full-batch and tail phases (100 steps)
  py analysis/rq1_sweep.py       # batch size x length cap, SparseSpec against vLLM
  py analysis/rq1_training.py    # four training batches
  py analysis/rq1_kv_share.py    # attention's share of vLLM's decode time

  say "RQ2: draft acceptance"
  py analysis/rq2_acceptance.py rq4-sparsespec-seed0 rq2-sparsespec-t065-seed0

  say "RQ3: time per GRPO step, and training curves"
  py analysis/rq3_speedup.py
  py analysis/train_curves.py

  say "RQ4: sample equivalence"
  local ref=rq4-vllm-seed0 k
  py analysis/rq4_equivalence.py $ref/step000 rq4-vllm-seed1/step000          # two vLLM seeds
  for k in 000 050 100; do
    py analysis/rq4_equivalence.py $ref/step$k rq4-sparsespec-seed0/step$k
  done
  py analysis/rq4_summary.py

  say "EAGLE-3 comparison"
  py analysis/rq2_eagle3.py

  say "Summary figures (one per research question) and the report's figures"
  py analysis/poster_figures.py
  py analysis/report_figures.py  # the report's own figures (figures/report_*)

  # The RQ4 power analysis was run before any RQ4 data existed. It downloads the tokenizer from
  # the Hugging Face Hub, so it is the one step that needs a network; skipped if that fails.
  say "RQ4 power analysis (needs network; optional)"
  if ! py analysis/rq4_power.py; then
    POWER_SKIPPED=1
    echo "skipped: could not run analysis/rq4_power.py (no network?)"
  fi

  say "Headline numbers (from analysis/out/)"
  py - <<'EOF'
import json
from pathlib import Path

out = Path("analysis/out")
load = lambda name: json.loads((out / name).read_text())

sp = load("rq3_speedup.json")["speedup"]
step, roll = sp["whole_step"]["ratio_of_totals"], sp["rollout"]["ratio_of_totals"]
print(f"GRPO step, vLLM time / SparseSpec time   {step['est']:.2f}  (95% CI {step['lo']:.2f}-{step['hi']:.2f}, {step['n']} paired steps)")
print(f"Rollout inside those steps               {roll['est']:.2f}  (95% CI {roll['lo']:.2f}-{roll['hi']:.2f})")

tr = load("rq1_training.json")["summary"]
print(f"Rollout tokens/s, 4 training batches     SparseSpec {tr['SparseSpec']['tok_s']:.2f}x in-loop vLLM; speculation off {tr['SparseSpec, no spec.']['tok_s']:.2f}x")

sw = load("rq1_sweep.json")["SparseSpec"]
ratios = [c["tokps_ratio"] for c in sw.values()]
print(f"Batch-size x length-cap sweep            {min(ratios):.2f}x to {max(ratios):.2f}x vLLM over {len(ratios)} cells")

rows = load("rq4_summary.json")["rows"]
ss = [r for r in rows if r["comparison"].startswith("SparseSpec")]
print(f"Sample equivalence (SparseSpec vs vLLM)  {sum(r['equivalent'] for r in ss)} of {len(ss)} tests inside their margins")

e3 = load("rq2_eagle3.json")
print(f"EAGLE-3 on vLLM, same 4 batches          {e3['training_batches']['mean_vs_inloop']['EAGLE-3']['tok_s']:.2f}x in-loop vLLM")
EOF

  say "Done"
  echo "Numbers: analysis/out/*.json    Figures: figures/"
  echo "git will now list the PDFs, and perhaps a few JSON files, as modified: PDFs embed their"
  echo "creation time, and floats differ in the last digit between machines. './reproduce.sh check'"
  echo "compares the numbers properly. To undo:"
  echo "  git checkout -- analysis/out figures"
}

check() {
  git rev-parse --is-inside-work-tree >/dev/null 2>&1 ||
    die "'check' compares against the committed files, so it needs a git checkout (not a zip download)"
  local started
  started="$(date +%s)"
  analysis
  say "Comparing recomputed numbers with the committed ones"
  # Compared as numbers, not bytes: the same code on another machine differs in the last digit or
  # two of a float. Figures are not compared (PDFs embed their creation time).
  REPRO_STARTED="$started" REPRO_POWER_SKIPPED="$POWER_SKIPPED" py - <<'EOF'
import json, math, os, subprocess, sys

REL = 1e-9
git = lambda *a: subprocess.run(["git", *a], check=True, capture_output=True, text=True).stdout
files = git("ls-files", "analysis/out/*.json").split()
if not files:
    sys.exit("no committed analysis/out/*.json to compare against")
started = int(os.environ["REPRO_STARTED"])
state = {"count": 0, "worst": 0.0}
bad = []

def is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)

def walk(a, b, path):
    if is_number(a) and is_number(b):
        state["count"] += 1
        if math.isnan(a) and math.isnan(b):
            return
        if not math.isclose(a, b, rel_tol=REL, abs_tol=1e-12):
            bad.append(f"{path}: {a!r} -> {b!r}")
        elif a != b:
            state["worst"] = max(state["worst"], abs(a - b) / max(abs(a), abs(b)))
    elif type(a) is not type(b):
        bad.append(f"{path}: {a!r} -> {b!r}")
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            bad.append(f"{path}: keys differ ({sorted(a.keys() ^ b.keys())})")
        for k in a.keys() & b.keys():
            walk(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        if len(a) != len(b):
            bad.append(f"{path}: length {len(a)} -> {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]")
    elif a != b:
        bad.append(f"{path}: {a!r} -> {b!r}")

stale = []
for f in files:
    if not os.path.exists(f):
        bad.append(f"{f}: committed, but missing after the run")
        continue
    if os.path.getmtime(f) < started:
        stale.append(f)
    walk(json.loads(git("show", f"HEAD:{f}")), json.load(open(f)), f)

new = git("ls-files", "--others", "--exclude-standard", "analysis/out").split()
if bad:
    print(f"{len(bad)} values differ from the committed ones (committed -> recomputed):")
    print("\n".join("  " + x for x in bad[:40]))
    sys.exit(1)
print(f"OK: {state['count']} numbers in {len(files)} files match the committed ones to a relative {REL:g} "
      f"(largest difference {state['worst']:.1e}).")
for f in stale:
    why = " (the power analysis was skipped)" if f.endswith("rq4_power.json") and os.environ.get("REPRO_POWER_SKIPPED") == "1" else ""
    print(f"NOT recomputed in this run, so not really checked: {f}{why}")
for f in new:
    print(f"New file with no committed counterpart: {f}")
if stale and not all(f.endswith("rq4_power.json") for f in stale):
    sys.exit(1)
EOF
}

# ------------------------------------------------------------------ GPU experiments (Modal)
# name | what it produces | how to bring the output back into results/ | command | cost when we ran it
GPU_TABLE='
debug|End-to-end check: 8 held-out problems x 2 samples on vLLM, then scored (about 5 min). Nothing in results/ depends on it|Nothing to copy; it has worked if the command ends with a table of scores|modal run --detach modal_app/bench.py --preset debug|$0.60
baseline|vLLM baseline GRPO run: 100 steps on 2x H100, with checkpoint exports and evals at steps 0/25/50/75/100 (needs a Modal secret named "wandb")|It writes to runs/baseline-vllm-seed0 on the Volume, next to a 20 GB trainer state: copy only config.json, metrics.jsonl, evals/ and engine_logs/ into results/baseline-vllm-seed0, and gzip the logs (gzip -9 -n), replacing the committed ones. The drift measure is a separate job to run afterwards: python -m modal_app.launch drift --run baseline-vllm-seed0. results/README.md describes the layout|modal deploy modal_app/baseline.py && python -m modal_app.launch train --run baseline-vllm-seed0 --steps 100|$99 in total, with smoke tests, evals and drift
sparsespec-train|SparseSpec GRPO run: 30 steps on 2x H100|It writes to runs/sparsespec-seed0 on the Volume, next to a 20 GB trainer state: copy only config.json, metrics.jsonl and engine_logs/ into results/sparsespec-seed0, and gzip the logs (gzip -9 -n), replacing the committed ones|modal run --detach modal_app/sparsespec.py::train --portable|$23 including one restart
vllm-rq1|vLLM rollout speed: training batch 1 and the batch-size x cap sweep|modal volume get bench-c results/rq1-vllm results/ --force; modal volume get bench-c results/rq1-sweep-vllm results/ --force|modal run --detach modal_app/bench.py --preset rq1-rerun && modal run --detach modal_app/bench.py --preset rq1-sweep|about $3
vllm-rq4|vLLM held-out samples at checkpoints 0/50/100, a second seed, and their scores|modal volume get bench-c results/rq4-vllm-seed0 results/ --force; modal volume get bench-c results/rq4-vllm-seed1 results/ --force|modal run --detach modal_app/bench.py --preset rq4 && modal run --detach modal_app/bench.py --preset noise && modal run --detach modal_app/bench.py --preset score-rq4 && modal run --detach modal_app/bench.py --preset score-noise|about $10
sparsespec-rq1|SparseSpec rollout speed on the same four training batches and the same sweep|modal volume get sparsespec-b results/rq1-sparsespec results/ --force; modal volume get sparsespec-b results/rq1-sweep-sparsespec results/ --force|modal run --detach modal_app/sparsespec.py::research --preset rq1-rerun --portable && modal run --detach modal_app/sparsespec.py::research --preset rq1-sweep --portable|not recorded per job
sparsespec-rq1-specoff|The same with speculation turned off|modal volume get sparsespec-b results/rq1-sparsespec-full results/ --force; modal volume get sparsespec-b results/rq1-sweep-sparsespec-full results/ --force|modal run --detach modal_app/sparsespec.py::research --preset rq1-rerun-full --portable && modal run --detach modal_app/sparsespec.py::research --preset rq1-sweep-full --portable|not recorded per job
sparsespec-rq4|SparseSpec held-out samples at checkpoints 0/50/100. They are NOT scored by this job|FIRST delete results/rq4-sparsespec-seed0/scores: those scores belong to our samples, and the analysis would silently pair them with yours. Then: modal volume get sparsespec-b results/rq4-sparsespec-seed0 results/ --force. To score the new samples with the common vLLM scorer: modal volume put bench-c results/rq4-sparsespec-seed0 results/rq4-sparsespec-seed0, then modal run --detach modal_app/bench.py --preset score-sparsespec, then modal volume get bench-c results/rq4-sparsespec-seed0 results/ --force (modal_app/bench.py documents this step; about $1)|modal run --detach modal_app/sparsespec.py::research --preset rq4 --portable|not recorded per job
sparsespec-rq2|SparseSpec held-out samples at temperature 0.65|modal volume get sparsespec-b results/rq2-sparsespec-t065-seed0 results/ --force|modal run --detach modal_app/sparsespec.py::research --preset rq2-t065 --portable|not recorded per job
eagle3|EAGLE-3 on vLLM: acceptance sets, the four training batches with a plain-vLLM control, the sweep, and the 8-sample check, all scored|for r in rq2-vllm-eagle3-seed0 rq1-vllm-eagle3 rq1-vllm-control-b rq1-sweep-vllm-eagle3 rq4-vllm-eagle3-seed2; do modal volume get eagle3-b results/$r results/ --force; done|modal run --detach modal_app/eagle3.py --preset acceptance && modal run --detach modal_app/eagle3.py --preset rq1-rerun && modal run --detach modal_app/eagle3.py --preset rq1-sweep && modal run --detach modal_app/eagle3.py --preset rq4-check|about $8
'

gpu_rows() { printf '%s' "$GPU_TABLE" | sed '/^$/d'; }

# SparseSpec and baseline launches return at once and the job runs in the background; the bench
# and EAGLE-3 presets block until the job has finished.
background_note() {
  case "$1" in
    *sparsespec.py::*|*modal_app.launch*)
      echo "These launches return at once: the jobs run in the background (two presets in one row run at the same time). Watch them with 'modal app list'; copy the output back only when they have finished." ;;
    *)
      echo "Keep this terminal open until the last command has finished: each waits for the one before it. If it is interrupted, run the same thing again; finished parts are skipped." ;;
  esac
}

gpu_list() {
  cat <<'EOF'
GPU experiments. Each runs on your own Modal account (https://modal.com) on H100 GPUs and writes
to a Modal Volume in your workspace. Checkpoints come from the public Hugging Face repo
christykl/sparsespec-grpo-baseline, so nothing has to be trained first. Except for "debug", the
committed results/ already hold our output of every job below.

The commands assume the project environment: run them through './reproduce.sh gpu NAME', or
activate it first ('source .venv/bin/activate', then 'modal setup' once). They need a git checkout.

SparseSpec jobs build the engine image from source on first use (pinned upstream commit; the
first build is slow, and we have not repeated it outside the workspace our runs used). They
need about 160 GiB of host memory, which the job definitions request. SparseSpec is not
reproducible for a fixed seed, so a rerun gives close but not identical numbers.

After bringing a job's output back as described under it, run ./reproduce.sh again.

EOF
  local name what after cmd cost
  gpu_rows | while IFS='|' read -r name what after cmd cost; do
    printf '%s\n    %s\n    cost in our run: %s\n    $ %s\n    afterwards: %s\n\n' "$name" "$what" "$cost" "$cmd" "$after"
  done
}

gpu_run() {
  local want="$1" yes="${2:-}" row name what after cmd cost workspace answer=""
  row="$(gpu_rows | awk -F'|' -v n="$want" '$1 == n')"
  [ -n "$row" ] || die "unknown experiment '$want' (see: ./reproduce.sh gpu list)"
  IFS='|' read -r name what after cmd cost <<<"$row"
  git rev-parse --is-inside-work-tree >/dev/null 2>&1 || die "the GPU jobs record the git commit, so they need a git checkout"
  setup
  # Asks Modal which workspace the current credentials belong to; fails if there are none.
  workspace="$(.venv/bin/modal token info 2>/dev/null | sed -n 's/^Workspace: //p')"
  [ -n "$workspace" ] || die "no Modal credentials found: run '.venv/bin/modal setup' first"
  # The held-out problems are not committed (only their ids); the jobs ship data/ into their images.
  [ -f data/rq4_heldout.jsonl ] || PYTHONPATH=. .venv/bin/python scripts/make_rq4_heldout.py \
    || die "could not build data/rq4_heldout.jsonl from the public MATH dataset (network?)"
  printf '%s\n  %s\n  Billed to Modal workspace: %s\n  Cost in our run: %s\n  Command:\n    %s\n' \
    "$name" "$what" "$workspace" "$cost" "$cmd"
  if [ "$yes" != "--yes" ]; then
    printf 'This spends money on the workspace above. Type yes to launch: '
    read -r answer || answer=""
    [ "$answer" = "yes" ] || die "not launched"
  fi
  printf '\n%s\n\n' "$(background_note "$cmd")"
  PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=. bash -euo pipefail -c "$cmd"
  printf '\nAfterwards: %s\nThen: ./reproduce.sh\n' "$after"
}

# ------------------------------------------------------------------ entry point
case "${1:-analysis}" in
  analysis) analysis ;;
  check) check ;;
  gpu)
    case "${2:-list}" in
      list) gpu_list ;;
      *) gpu_run "$2" "${3:-}" ;;
    esac ;;
  -h|--help|help) sed -n '2,14p' "$SELF" | sed 's/^# \{0,1\}//' ;;
  *) die "unknown command '$1' (try: ./reproduce.sh --help)" ;;
esac

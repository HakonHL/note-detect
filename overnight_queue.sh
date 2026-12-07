#!/usr/bin/env bash
# Unattended experiment queue: one training at a time, memory guard, retry of missing seeds, benchmark after each run.
set -u
cd "$(dirname "$0")"
ROOT=artifacts/overnight_20261126
LOG=$ROOT/queue.log
PY=.venv/bin/python
read -ra SEEDS <<< "${QUEUE_SEEDS:-42 43 44}"
BASE=(train --common-harmony --asymmetric-chords --ringing-scenes --full-coverage-split --stream-batches
      --seed 20261029 --widths 16 32 48)
export TF_CPP_MIN_LOG_LEVEL=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$ROOT/benchmarks"
exec 9>"$ROOT/queue.lock"
flock -n 9 || { echo "queue already running"; exit 1; }

say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

# A pitch run peaks near 6 GiB; an out-of-memory kill is retried below, this only avoids starting into one.
wait_for_memory() {
  local available=0
  for _ in $(seq 30); do
    available=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
    (( available >= 7500 )) && return 0
    say "waiting for memory: ${available} MiB available"
    sleep 60
  done
  say "starting anyway with ${available} MiB available"
}

missing_seeds() {
  local name=$1 seed attempt missing=()
  for seed in "${SEEDS[@]}"; do
    local found=0
    for attempt in "$ROOT/$name"_a?; do
      [[ -f $attempt/float_seed$seed.keras ]] && grep -q "^SEED $seed " "$attempt.log" 2>/dev/null && found=1
    done
    (( found )) || missing+=("$seed")
  done
  echo "${missing[*]:-}"
}

run_pitch() {
  local name=$1; shift
  local attempt seeds out code labels=()
  for attempt in 1 2 3 4 5; do
    seeds=$(missing_seeds "$name")
    [[ -z $seeds ]] && break
    out=$ROOT/${name}_a$attempt
    [[ -e $out || -e $out.log ]] && continue
    wait_for_memory
    say "START $name attempt $attempt seeds $seeds: $*"
    # shellcheck disable=SC2086
    timeout --signal=KILL 6h $PY -u train_all_events.py "${BASE[@]}" --seeds $seeds "$@" --out "$out" > "$out.log" 2>&1
    code=$?
    say "END $name attempt $attempt exit $code; seeds still missing: '$(missing_seeds "$name")'"
    sleep 20
  done
  for out in "$ROOT/$name"_a?; do
    [[ -d $out ]] && labels+=("$(basename "$out")=$out")
  done
  (( ${#labels[@]} )) && timeout 30m $PY benchmark_pitch_run.py --out "$ROOT/benchmarks" "${labels[@]}" 2>/dev/null \
    | grep ' thr ' | tee -a "$LOG"
}

run_onset() {
  local name=$1; shift
  local data=$ROOT/onset_${name}_data models=$ROOT/onset_${name}_models
  [[ -e $models ]] && return 0
  say "START onset $name"
  [[ -e $data ]] || $PY auto_label_onsets.py merge --inputs "$@" --out "$data" >> "$LOG" 2>&1
  timeout 2h $PY -u train_onset_detector_pilot.py --data "$data" --out "$models" --seeds 42 43 44 --epochs 40 \
    > "$models.log" 2>&1
  say "END onset $name exit $?"
}

say "QUEUE START (pid $$)"
# --batch FILE: one experiment per line (name, then training flags), seeds from QUEUE_SEEDS.
if [[ ${1:-} == --batch ]]; then
  while read -r -u 3 name flags; do
    [[ -z $name || $name == \#* ]] && continue
    # shellcheck disable=SC2086
    run_pitch "$name" $flags
  done 3< "$2"
  say "QUEUE DONE"
  exit 0
fi
# With arguments: one experiment only (name, then training flags), seeds from QUEUE_SEEDS.
if (( $# )); then
  run_pitch "$@"
  say "QUEUE DONE"
  exit 0
fi
ONSET_BASE=artifacts/onset_new3_scrape_hammer_data_20261124
run_onset chordhammer1 $ONSET_BASE artifacts/synth_chord_hammerons_20261117
run_onset chordhammer12 $ONSET_BASE artifacts/synth_chord_hammerons_20261117 artifacts/synth_chord_hammerons_2note_20261117

run_pitch fullstrum --full-strum-scale 1
run_pitch false3 --chord-false-loss-weight 3
run_pitch lrdecay --lr-decay
run_pitch fullstrum2 --full-strum-scale 2
run_pitch fullstrum_muted --full-strum-scale 1 --muted-scenes --muted-alone-only --muted-scale 0.5
run_pitch fullstrum_false3_lrdecay --full-strum-scale 1 --chord-false-loss-weight 3 --lr-decay
run_pitch fullstrum_miss1 --full-strum-scale 1 --chord-miss-three-loss-weight 1 --chord-miss-four-loss-weight 1
run_pitch legato --legato-scenes
run_pitch fullstrum_half --full-strum-scale 0.5
say "QUEUE DONE"

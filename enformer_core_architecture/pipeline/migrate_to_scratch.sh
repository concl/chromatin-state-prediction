#!/bin/bash
# migrate_to_scratch.sh -- move heavy Enformer data off the $HOME quota onto scratch,
# leaving a symlink behind so every existing path keeps resolving.
# =============================================================================
# Home on Hoffman2 is capped at ~55 GB. Checkpoints (~1 GB each) and binned
# dataframes blow through that. This script relocates a whitelisted set of heavy
# artifacts to $SCRATCH_ROOT and replaces each with an absolute symlink, so
# run_pipeline.sh (which derives every path from ENFORMER_DIR) needs no edits.
#
# Migration is copy -> verify -> delete -> symlink. The source is removed ONLY
# after file count and apparent byte size both match on the destination.
#
# Usage:
#   ./migrate_to_scratch.sh cold      # items no running job touches (default)
#   ./migrate_to_scratch.sh hot       # the active-tag items; run AFTER the job ends
#   DRY_RUN=1 ./migrate_to_scratch.sh cold
#
# Env overrides:
#   SCRATCH_ROOT   destination root      (default /u/scratch/a/aparikh/enformer)
#   HOME_ROOT      source project root   (default /u/home/a/aparikh/chromatin-state-prediction/enformer_core_architecture)
#   ACTIVE_TAGS    space-separated tags to protect from the 'cold' phase
#   DRY_RUN=1      print the plan, change nothing
# =============================================================================
set -euo pipefail

SCRATCH_ROOT="${SCRATCH_ROOT:-/u/scratch/a/aparikh/enformer}"
HOME_ROOT="${HOME_ROOT:-/u/home/a/aparikh/chromatin-state-prediction/enformer_core_architecture}"
PHASE="${1:-cold}"
DRY_RUN="${DRY_RUN:-0}"
ACTIVE_TAGS="${ACTIVE_TAGS:-IHECRE00000001}"

# Items safe to move while a job for an ACTIVE_TAG is running.
COLD_ITEMS=(
    "templates.zip"
    "playground/enformer_IHECRE00000001_raw_final.pt"
    "playground/enformer_IHECRE00000002_raw_final.pt"
    "playground/enformer_IHECRE00000004_raw_final.pt"
    "playground/enformer_IHECRE00000004_raw_final_best.pt"
    "playground/checkpoints_IHECRE00000001"
    "playground/checkpoints_IHECRE00000002"
    "playground/checkpoints_IHECRE00000004"
    "playground/checkpoints_IHECRE00000008"
    "playground/checkpoints_IHECRE00000009"
    "playground/checkpoints_IHECRE00000010"
    "playground/checkpoints_IHECRE00000011"
    "playground/checkpoints_IHECRE00001475"
    "playground/checkpoints_IHECRE00001475_chr19_smoke"
    "playground/playground"
    "shared_data/binned_dataframe_IHECRE00000001"
    "shared_data/binned_dataframe_IHECRE00000002"
    "shared_data/binned_dataframe_IHECRE00000004"
    "shared_data/binned_dataframe_IHECRE00000008"
    "shared_data/binned_dataframe_IHECRE00000009"
    "shared_data/binned_dataframe_IHECRE00000010"
    "shared_data/binned_dataframe_IHECRE00000011"
    "shared_data/binned_dataframe_IHECRE00001475"
    "shared_data/binned_dataframe_IHECRE00001475_chr19_smoke"
    "shared_data/binned_dataframe_enformer"
)

# Items belonging to the active tag -- only after that job finishes.
HOT_ITEMS=(
    "playground/checkpoints_IHECRE00000001"
    "playground/enformer_IHECRE00000001_raw_final.pt"
    "shared_data/binned_dataframe_IHECRE00000001"
    "shared_data/human_genome"
)

case "${PHASE}" in
    cold) ITEMS=("${COLD_ITEMS[@]}") ;;
    hot)  ITEMS=("${HOT_ITEMS[@]}")  ;;
    *) echo "ERROR: phase must be 'cold' or 'hot', got '${PHASE}'" >&2; exit 2 ;;
esac

echo "=============================================================================="
echo " migrate_to_scratch.sh"
echo "=============================================================================="
echo "  phase                : ${PHASE}"
echo "  HOME_ROOT            : ${HOME_ROOT}"
echo "  SCRATCH_ROOT         : ${SCRATCH_ROOT}"
echo "  ACTIVE_TAGS          : ${ACTIVE_TAGS}"
echo "  DRY_RUN              : ${DRY_RUN}"
echo "  items in this phase  : ${#ITEMS[@]}"
echo "  started              : $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "=============================================================================="
echo

[[ -d "${HOME_ROOT}" ]] || { echo "ERROR: HOME_ROOT does not exist: ${HOME_ROOT}" >&2; exit 1; }

# --- Guard: refuse the 'hot' phase while a job for an active tag is running ----
if [[ "${PHASE}" == "hot" ]]; then
    if qstat -u "${USER}" 2>/dev/null | grep -qE '\s(r|qw|t)\s'; then
        echo "ERROR: you still have running/queued jobs. The 'hot' phase moves data" >&2
        echo "       those jobs are reading. Wait for them to finish:" >&2
        qstat -u "${USER}" >&2
        exit 1
    fi
fi

mkdir -p "${SCRATCH_ROOT}"

count_files() { find "$1" -type f 2>/dev/null | wc -l; }
count_bytes() { du -sb --apparent-size "$1" 2>/dev/null | awk '{print $1}'; }

MOVED=0; SKIPPED=0; FAILED=0; FREED_BYTES=0

for REL in "${ITEMS[@]}"; do
    SRC="${HOME_ROOT}/${REL}"
    DST="${SCRATCH_ROOT}/${REL}"

    if [[ -L "${SRC}" ]]; then
        echo "[skip]    ${REL} -- already a symlink -> $(readlink "${SRC}")"
        SKIPPED=$((SKIPPED + 1)); continue
    fi
    if [[ ! -e "${SRC}" ]]; then
        echo "[skip]    ${REL} -- not present in ${HOME_ROOT}"
        SKIPPED=$((SKIPPED + 1)); continue
    fi
    # In the cold phase, never touch anything named for an active tag.
    if [[ "${PHASE}" == "cold" ]]; then
        for TAG in ${ACTIVE_TAGS}; do
            if [[ "${REL}" == *"${TAG}"* ]]; then
                echo "[guard]   ${REL} -- matches active tag ${TAG}, refusing in cold phase"
                SKIPPED=$((SKIPPED + 1)); continue 2
            fi
        done
    fi

    SRC_FILES="$(count_files "${SRC}")"
    SRC_BYTES="$(count_bytes "${SRC}")"
    echo "[move]    ${REL}  (${SRC_FILES} files, $(numfmt --to=iec "${SRC_BYTES}"))"

    if [[ "${DRY_RUN}" == "1" ]]; then
        echo "          DRY_RUN: would rsync -> ${DST}, verify, delete source, symlink"
        continue
    fi

    mkdir -p "$(dirname "${DST}")"
    if ! rsync -a --no-compress "${SRC}" "$(dirname "${DST}")/"; then
        echo "          ERROR: rsync failed for ${REL}; source left untouched" >&2
        FAILED=$((FAILED + 1)); continue
    fi

    DST_FILES="$(count_files "${DST}")"
    DST_BYTES="$(count_bytes "${DST}")"
    if [[ "${SRC_FILES}" != "${DST_FILES}" || "${SRC_BYTES}" != "${DST_BYTES}" ]]; then
        echo "          ERROR: verification FAILED for ${REL}" >&2
        echo "                 src: ${SRC_FILES} files / ${SRC_BYTES} bytes" >&2
        echo "                 dst: ${DST_FILES} files / ${DST_BYTES} bytes" >&2
        echo "                 source left untouched; destination left for inspection" >&2
        FAILED=$((FAILED + 1)); continue
    fi
    echo "          verified: ${DST_FILES} files / $(numfmt --to=iec "${DST_BYTES}") match"

    rm -rf "${SRC}"
    ln -s "${DST}" "${SRC}"
    echo "          symlinked: ${SRC} -> ${DST}"
    MOVED=$((MOVED + 1)); FREED_BYTES=$((FREED_BYTES + SRC_BYTES))
done

echo
echo "=============================================================================="
echo " summary (phase: ${PHASE})"
echo "=============================================================================="
echo "  migrated   : ${MOVED}"
echo "  skipped    : ${SKIPPED}"
echo "  failed     : ${FAILED}"
echo "  home freed : $(numfmt --to=iec "${FREED_BYTES}") (${FREED_BYTES} bytes)"
echo "  finished   : $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "=============================================================================="
[[ "${FAILED}" -eq 0 ]]

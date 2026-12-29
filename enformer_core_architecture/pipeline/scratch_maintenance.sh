#!/bin/bash
# scratch_maintenance.sh -- report purge exposure for Enformer data on scratch,
# verify the symlink layer, and optionally mirror to durable project storage.
# =============================================================================
# Scratch on Hoffman2 is NOT backed up and IS subject to the cluster purge
# policy. The durable answer to "will my checkpoints survive" is a real copy on
# project storage, not a refreshed timestamp -- refreshing atime/mtime purely
# to dodge the purge is circumventing a shared-resource policy, and it still
# leaves a single un-backed-up copy of every checkpoint. So this script
# reports and mirrors; it does not run `touch` over the tree.
#
# Usage:
#   ./scratch_maintenance.sh              # report only
#   ./scratch_maintenance.sh --backup     # report, then mirror to BACKUP_ROOT
#
# Env overrides:
#   SCRATCH_ROOT  data location on scratch (default /u/scratch/a/aparikh/enformer)
#   HOME_ROOT     project root in $HOME    (default /u/home/a/aparikh/chromatin-state-prediction)
#   BACKUP_ROOT   durable mirror target    (default /u/project/ernst/aparikh/enformer_backup)
#   WARN_DAYS     age at which to warn     (default 10, against a ~14-day purge)
# =============================================================================
set -uo pipefail

SCRATCH_ROOT="${SCRATCH_ROOT:-/u/scratch/a/aparikh/enformer}"
HOME_ROOT="${HOME_ROOT:-/u/home/a/aparikh/chromatin-state-prediction}"
BACKUP_ROOT="${BACKUP_ROOT:-/u/project/ernst/aparikh/enformer_backup}"
WARN_DAYS="${WARN_DAYS:-10}"
DO_BACKUP=0
[[ "${1:-}" == "--backup" ]] && DO_BACKUP=1

echo "=============================================================================="
echo " scratch_maintenance.sh -- $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "=============================================================================="
echo "  SCRATCH_ROOT : ${SCRATCH_ROOT}"
echo "  HOME_ROOT    : ${HOME_ROOT}"
echo "  BACKUP_ROOT  : ${BACKUP_ROOT}"
echo "  WARN_DAYS    : ${WARN_DAYS}"
echo "  mode         : $([[ ${DO_BACKUP} -eq 1 ]] && echo 'report + backup' || echo 'report only')"
echo "  host         : $(hostname)"
echo "=============================================================================="
echo

STATUS=0

# --- 1. Does the data still exist? -------------------------------------------
if [[ ! -d "${SCRATCH_ROOT}" ]]; then
    echo "CRITICAL: ${SCRATCH_ROOT} does not exist."
    echo "          If it was purged, restore from ${BACKUP_ROOT} if a mirror exists."
    exit 2
fi

TOTAL_FILES="$(find "${SCRATCH_ROOT}" -type f 2>/dev/null | wc -l)"
TOTAL_SIZE="$(du -sh "${SCRATCH_ROOT}" 2>/dev/null | awk '{print $1}')"
echo "[data]    ${TOTAL_FILES} files, ${TOTAL_SIZE} under ${SCRATCH_ROOT}"

# --- 2. Purge exposure --------------------------------------------------------
AT_RISK="$(find "${SCRATCH_ROOT}" -type f -atime "+${WARN_DAYS}" 2>/dev/null | wc -l)"
OLDEST_DAYS="$(find "${SCRATCH_ROOT}" -type f -printf '%A@\n' 2>/dev/null \
    | sort -n | head -1 \
    | awk -v now="$(date +%s)" '{ if ($1 > 0) printf "%d", (now - $1) / 86400 }')"
echo "[age]     oldest access time: ${OLDEST_DAYS:-n/a} days ago"
if [[ "${AT_RISK}" -gt 0 ]]; then
    echo "[WARN]    ${AT_RISK} file(s) not accessed in over ${WARN_DAYS} days."
    echo "          These are approaching the scratch purge horizon. The fix is a"
    echo "          durable copy (--backup), not a timestamp refresh."
    STATUS=1
else
    echo "[age]     no files past the ${WARN_DAYS}-day warning threshold"
fi

# --- 3. Symlink integrity -----------------------------------------------------
LINKS="$(find "${HOME_ROOT}/enformer_core_architecture/shared_data" "${HOME_ROOT}"/exp_* "${HOME_ROOT}"/ablation_* "${HOME_ROOT}"/distill_* \
    -maxdepth 3 -type l 2>/dev/null | sort -u)"
LINK_COUNT="$(echo "${LINKS}" | grep -c . || true)"
DANGLING="$(find "${HOME_ROOT}/enformer_core_architecture/shared_data" "${HOME_ROOT}"/exp_* "${HOME_ROOT}"/ablation_* "${HOME_ROOT}"/distill_* \
    -maxdepth 3 -xtype l 2>/dev/null | sort -u)"
if [[ -n "${DANGLING}" ]]; then
    echo "[CRITICAL] dangling symlinks -- scratch targets are GONE:"
    echo "${DANGLING}" | while read -r L; do
        [[ -n "${L}" ]] && echo "           ${L} -> $(readlink "${L}")"
    done
    STATUS=2
else
    echo "[links]   ${LINK_COUNT} symlink(s) checked, all resolve"
fi

# --- 4. Optional durable mirror ----------------------------------------------
if [[ ${DO_BACKUP} -eq 1 ]]; then
    echo
    echo "[backup]  mirroring ${SCRATCH_ROOT} -> ${BACKUP_ROOT}"
    if ! mkdir -p "${BACKUP_ROOT}" 2>/dev/null; then
        echo "[backup]  ERROR: cannot create ${BACKUP_ROOT}"
        exit 2
    fi
    if rsync -a --delete --info=stats2 "${SCRATCH_ROOT}/" "${BACKUP_ROOT}/"; then
        echo "[backup]  OK -- durable copy now at ${BACKUP_ROOT}"
        echo "[backup]  $(du -sh "${BACKUP_ROOT}" 2>/dev/null | awk '{print $1}') mirrored"
    else
        echo "[backup]  ERROR: rsync failed"
        STATUS=2
    fi
fi

echo
echo "=============================================================================="
echo " exit status ${STATUS}  (0 = healthy, 1 = purge warning, 2 = data problem)"
echo "=============================================================================="
exit "${STATUS}"

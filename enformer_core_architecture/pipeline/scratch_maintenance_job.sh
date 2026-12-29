#!/bin/bash
#$ -N enfmaint
#$ -o /u/home/a/aparikh/chromatin-state-prediction/enformer_core_architecture/pipeline/logs/maint.$JOB_ID.log
#$ -j y
#$ -l h_rt=8:00:00,h_data=4G
#$ -pe shared 1
#$ -M $USER@mail
#$ -m a
#
# scratch_maintenance_job.sh -- scheduler-managed replacement for the crontab
# entry that ran scratch_maintenance.sh every 5 days.
# =============================================================================
# Why this instead of cron: a user crontab lives on a single login node. It
# fires only while that specific node is up and running the daemon, it is
# invisible to `qstat`, it competes with interactive work on a shared login
# node, and nothing retries it if the node reboots. Running the maintenance as
# an ordinary batch job puts it on the scheduler that already governs every
# other piece of this pipeline: it is queued, logged, mailed on failure, and
# visible to `qstat` like anything else.
#
# The recurrence is a chain -- each run submits its own successor with
# `qsub -a`, the UGE start-time flag, INTERVAL_DAYS ahead.
#
# Submit the first link by hand (once):
#   qsub /u/home/a/aparikh/chromatin-state-prediction/enformer_core_architecture/pipeline/scratch_maintenance_job.sh
#
# Stop the chain (the running job finishes, but submits no successor):
#   touch /u/home/a/aparikh/chromatin-state-prediction/enformer_core_architecture/pipeline/.stop_maintenance_chain
# Resume it by deleting that file and submitting once by hand again.
#
# Inspect it:
#   qstat -u $USER            # the pending successor shows up here
#   ls -t /u/home/a/aparikh/chromatin-state-prediction/enformer_core_architecture/pipeline/logs/
# =============================================================================
set -uo pipefail

INTERVAL_DAYS="${INTERVAL_DAYS:-5}"
SCRIPTS_DIR="/u/home/a/aparikh/chromatin-state-prediction/enformer_core_architecture/pipeline"
# Absolute, not $0: UGE runs a *copy* of this script out of the spool
# directory, so $0 points somewhere under /work that no successor could find.
SELF="${SCRIPTS_DIR}/scratch_maintenance_job.sh"
STOP_FILE="${SCRIPTS_DIR}/.stop_maintenance_chain"
JOB_NAME="enfmaint"

echo "=============================================================================="
echo " scratch_maintenance_job.sh"
echo "=============================================================================="
echo "  job id         : ${JOB_ID:-<none>}"
echo "  host           : $(hostname)"
echo "  started        : $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "  self           : ${SELF}"
echo "  interval days  : ${INTERVAL_DAYS}"
echo "  stop file      : ${STOP_FILE} ($([[ -e "${STOP_FILE}" ]] && echo PRESENT || echo absent))"
echo "=============================================================================="
echo

# --- 1. Chain the successor FIRST -------------------------------------------
# Deliberately before the work: if the maintenance run itself fails, is killed,
# or exceeds h_rt, the chain must not die with it. A broken chain silently
# stops all future backups, which is a worse failure than one skipped run.
QSUB="$(command -v qsub || echo /u/local/bin/qsub)"
QSTAT="$(command -v qstat || echo /u/local/bin/qstat)"
if [[ ! -x "${QSUB}" ]]; then
    echo "ERROR: qsub not found on $(hostname); cannot chain a successor." >&2
    echo "       Resubmit by hand: qsub ${SELF}" >&2
elif [[ -e "${STOP_FILE}" ]]; then
    echo "[chain]   stop file present -- not submitting a successor. Chain ends here."
else
    # Don't stack duplicates if a successor is somehow already pending.
    PENDING="$("${QSTAT}" -u "${USER}" 2>/dev/null \
        | awk -v n="${JOB_NAME}" -v self="${JOB_ID:-0}" '$3==n && $1!=self' | wc -l)"
    if [[ "${PENDING}" -gt 0 ]]; then
        echo "[chain]   a '${JOB_NAME}' job is already queued -- not submitting another:"
        "${QSTAT}" -u "${USER}" 2>/dev/null | awk -v n="${JOB_NAME}" '$3==n {print "          "$0}'
    else
        NEXT_START="$(date -d "+${INTERVAL_DAYS} days" '+%Y%m%d%H%M')"
        echo "[chain]   submitting successor to start on or after ${NEXT_START}"
        if "${QSUB}" -a "${NEXT_START}" "${SELF}"; then
            echo "[chain]   successor queued"
        else
            echo "ERROR: failed to queue successor. Resubmit by hand: qsub ${SELF}" >&2
        fi
    fi
fi
echo

# --- 2. Do the actual maintenance -------------------------------------------
echo "[work]    running scratch_maintenance.sh --backup"
echo
"${SCRIPTS_DIR}/scratch_maintenance.sh" --backup
WORK_EXIT=$?
echo
echo "=============================================================================="
echo " scratch_maintenance.sh exit ${WORK_EXIT}  (0 = healthy, 1 = purge warning, 2 = data problem)"
echo " finished: $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "=============================================================================="

# Surface a real data problem as a job failure so UGE mails on it (-m a).
[[ "${WORK_EXIT}" -le 1 ]]

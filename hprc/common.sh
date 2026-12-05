# Sourced by the .slurm jobs (after cd "$REPO_DIR").
# 1) Every job's log ends up in $SCRATCH/new_models/logs, also when it was submitted with plain
#    sbatch (Slurm writes %x-%j.out to the submission folder then, since #SBATCH can't use $SCRATCH).
# 2) code_version: the commit, from git or, for the tarball, from its GIT_COMMIT file.
LOGDIR="${LOGDIR:-$SCRATCH/new_models/logs}"
mkdir -p "$LOGDIR"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  _out=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^ *StdOut=//p')
  _canon () { (cd "$1" 2>/dev/null && pwd -P) || echo "$1"; }
  if [[ -z "$_out" || "$(_canon "$(dirname "$_out")")" != "$(_canon "$LOGDIR")" ]]; then
    exec > >(tee -a "$LOGDIR/${SLURM_JOB_NAME:-job}-$SLURM_JOB_ID.out") 2>&1
    echo "(log copy: $LOGDIR/${SLURM_JOB_NAME:-job}-$SLURM_JOB_ID.out)"
  fi
fi
code_version () { git rev-parse --short HEAD 2>/dev/null || cat GIT_COMMIT 2>/dev/null || echo unknown; }

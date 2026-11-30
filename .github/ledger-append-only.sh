#!/usr/bin/env bash
# Fail if a .jsonl under ledger/ (fills/ included) at the base commit is gone from HEAD or no longer starts with its old bytes.
# Base is $1, else the merge base with origin/main. All-zero $1 (main created) or base == HEAD skips;
# no base skips locally and fails in CI.
# ponytail: checks the base against the tip only. An edit undone within one push passes, and a commit
# that edits this script runs the edited copy; branch protection on main is the guard for both.
set -euo pipefail
case ${1:-} in 0000000000000000000000000000000000000000) echo "ledger append-only: new branch, skipped"; exit 0 ;; esac
base=${1:-$(git merge-base origin/main HEAD 2>/dev/null || true)}
if [ -z "$base" ]; then
  [ -n "${CI:-}" ] && { echo "::error::ledger append-only: no base commit to compare with"; exit 1; }
  echo "ledger append-only: no base commit, skipped"
  exit 0
fi
base=$(git rev-parse --verify "$base^{commit}")
if [ "$base" = "$(git rev-parse HEAD)" ]; then
  echo "ledger append-only: base is HEAD, skipped"
  exit 0
fi
listing=$(mktemp)
trap 'rm -f "$listing"' EXIT
git ls-tree -r -z --name-only "$base" ledger/ > "$listing"  # a failed read stops here, under set -e
bad=0
while IFS= read -r -d '' f; do
  case $f in *.jsonl) ;; *) continue ;; esac
  if [ "$(git cat-file -t "HEAD:$f" 2>/dev/null)" != blob ]; then
    echo "::error file=$f::$f was deleted or replaced; ledger files are append-only"
    bad=1
  elif [ "$(git cat-file -s "$base:$f")" != 0 ] &&
    ! cmp -s -n "$(git cat-file -s "$base:$f")" <(git cat-file blob "$base:$f") <(git cat-file blob "HEAD:$f"); then
    echo "::error file=$f::$f changed or lost a line from $base; ledger lines may only be appended"
    bad=1
  fi
done < "$listing"
[ $bad = 0 ] && echo "ledger append-only: ok against $base"
exit $bad

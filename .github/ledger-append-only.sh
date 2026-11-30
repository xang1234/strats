#!/usr/bin/env bash
# Fail if a ledger/*.jsonl at the base commit is gone from HEAD or no longer starts with its old bytes.
# Base is $1, else the merge base with origin/main. No base, or base == HEAD, skips.
set -euo pipefail
base=${1:-$(git merge-base origin/main HEAD 2>/dev/null || true)}
[ -n "$base" ] && base=$(git rev-parse --verify "$base^{commit}")
if [ -z "$base" ] || [ "$base" = "$(git rev-parse HEAD)" ]; then
  echo "ledger append-only: no base commit, skipped"
  exit 0
fi
files=$(git ls-tree --name-only "$base" ledger/)
bad=0
for f in $files; do
  case $f in *.jsonl) ;; *) continue ;; esac
  if ! git cat-file -e "HEAD:$f" 2>/dev/null; then
    echo "::error file=$f::$f was deleted; ledger files are append-only"
    bad=1
  elif ! cmp -s -n "$(git cat-file -s "$base:$f")" <(git cat-file blob "$base:$f") <(git cat-file blob "HEAD:$f"); then
    echo "::error file=$f::$f changed or lost a line from $base; ledger lines may only be appended"
    bad=1
  fi
done
[ $bad = 0 ] && echo "ledger append-only: ok against $base"
exit $bad

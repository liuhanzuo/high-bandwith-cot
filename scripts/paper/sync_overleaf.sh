#!/usr/bin/env bash
# Mirror HBCOT main into the Overleaf project (2026-12-14).
# GitHub is the source of truth: this copies each new commit on main into the Overleaf project's git
# branch. Overleaf's git bridge wants a token, generated at Overleaf -> Account Settings -> Git
# Integration; store it alone in $TOKEN_FILE (chmod 600). A push that is not a fast-forward is
# refused unless FORCE=1 -- force would silently drop browser edits.
# Usage: sync_overleaf.sh [--once]   (default: poll every 60 s)
set -uo pipefail
PROJ=${PROJ:-6b1f75b6cb58a653344f4c4c}
GH=${GH:-git@github.com:liuhanzuo/HBCOT.git}
TOKEN_FILE=${TOKEN_FILE:-/jfs/liuhanzuo/cot-research/paper/overleaf_token}
W=${W:-/tmp/overleaf-mirror}
LOG=${LOG:-/tmp/overleaf_sync.log}

[ -s "$TOKEN_FILE" ] || { echo "missing $TOKEN_FILE (Overleaf git token)"; exit 1; }
URL="https://git:$(tr -d '[:space:]' < "$TOKEN_FILE")@git.overleaf.com/${PROJ}"

[ -d "$W/.git" ] || git clone -q "$GH" "$W" || exit 1
cd "$W" || exit 1
git remote set-url origin "$GH"

branch=$(git ls-remote --heads "$URL" 2>/dev/null | sed -n 's#.*refs/heads/##p' | head -1)
[ -n "$branch" ] || { echo "cannot read the Overleaf branch (bad token?)"; exit 1; }

last=""
sync_once() {
  git fetch -q origin main || return 1
  h=$(git rev-parse origin/main)
  [ "$h" = "$last" ] && return 0
  force=""
  [ "${FORCE:-0}" = 1 ] && force="--force"
  if git push -q $force "$URL" "origin/main:refs/heads/$branch" 2>>"$LOG"; then
    last=$h; echo "$(date +%H:%M:%S) pushed $h to overleaf/$branch"
  else
    echo "$(date +%H:%M:%S) push of $h rejected (Overleaf has edits?); set FORCE=1 to overwrite"
    last=$h     # do not retry the same commit every minute
  fi
}

if [ "${1:-}" = "--once" ]; then sync_once; exit $?; fi
while true; do sync_once >>"$LOG" 2>&1; sleep 60; done

#!/usr/bin/env bash
# tools/card_tests/harness/win4.sh - a card window that takes the cards atomically (win4 of
# win.sh / win2.sh / win3.sh; the originals live in the manager's harness folder and are never
# edited here - this is the copy the 12-06 incident asks for).
#
# The 12-06 incident: two windows started within seconds and BOTH passed the CLAIM check - the
# check and the write were separate steps, so the second window read /tmp/gpu-status before the
# first had written its line, and both took the cards.  Here the check and the write are ONE
# step under `flock` on GPU_STATUS_LOCK (default /tmp/gpu-status.lock), and the lock is HELD
# for the whole window, so a second window either waits (saying who holds the cards) or, with
# --refuse, exits 9 naming the holder.  A window killed outright releases the lock with it (the
# kernel closes the fd); its stale CLAIM line is the old story and no worse than before.
#
# Kept from win.sh..win3.sh: the hold (the CLAIM line lives as long as the window), the
# llama-swap stop (and its start again when the window ends, if it was running), the clock lock
# and the restore.  Fixed where the incident bites: the cleanup trap kills ONLY the 8091-8099
# test servers THIS window started - their pids are recorded in $WIN_PIDFILE as they start
# (win4_serve PORT -- CMD..., or `echo $! >> "$WIN_PIDFILE"` by hand); it never kills by port,
# so another window's server on the same port is never touched.
#
#   win4.sh NAME [--dry] [--refuse] [-- CMD...]
#
# NAME      this window's holder name; the claim line reads "CLAIM win4-NAME: window <date>".
# --dry     no systemctl / clock / sudo call at all (the claim protocol still runs) - the test.
# --refuse  exit 9 naming the holder instead of waiting for the cards.
# CMD...    run under the claim (its exit status is the window's); with no CMD the window holds
#           the cards until it is ended (Ctrl-C / SIGTERM).
#
# Env overrides (the test points them inside the worktree):
#   GPU_STATUS_FILE  the claim file                   (default /tmp/gpu-status)
#   GPU_STATUS_LOCK  the flock file                   (default /tmp/gpu-status.lock)
#   WIN_CLOCK_CMD    the clock lock/unlock command    (default "sudo -n llm-gpu-clocks")
#   WIN_SWAP_UNIT    the supervisor unit stopped      (default llama-swap)
#   WIN_WAIT_SECS    the wait loop's pause            (default 5)
#   WIN_PIDFILE      this window's server pid record  (default /tmp/win4-NAME.pids)
set -u

NAME=${1:?usage: win4.sh NAME [--dry] [--refuse] [-- CMD...]}
shift
DRY=0; REFUSE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dry) DRY=1; shift ;;
    --refuse) REFUSE=1; shift ;;
    --) shift; break ;;
    *) echo "win4: unknown option $1" >&2; exit 2 ;;
  esac
done

STATUS=${GPU_STATUS_FILE:-/tmp/gpu-status}
LOCKF=${GPU_STATUS_LOCK:-/tmp/gpu-status.lock}
ME="CLAIM win4-$NAME:"
WAIT_SECS=${WIN_WAIT_SECS:-5}
PIDF=${WIN_PIDFILE:-/tmp/win4-$NAME.pids}
SWAP_UNIT=${WIN_SWAP_UNIT:-llama-swap}
: > "$PIDF"                       # a new window starts with no servers recorded
export NAME PIDF WIN_PIDFILE="$PIDF"

CLAIMED=0; CLOCK_LOCKED=0; SWAP_WAS_ACTIVE=0

others() {                        # the other holders' lines (the house CLAIM / BUSY / WAIT shape)
  [ -f "$STATUS" ] || return 0
  grep -E '^(CLAIM|BUSY|WAIT) ' "$STATUS" 2>/dev/null | grep -vF "$ME" || true
}

cleanup() {
  local rc=$?
  [ "$#" -gt 0 ] && rc=$1
  trap - EXIT INT TERM
  kill_servers                   # 1. the test servers THIS window started - recorded pids only
  unlock_clocks                  # 2. the clocks back
  start_swap                     # 3. llama-swap back, if it was running
  release                        # 4. the claim line, under the lock this window still holds
  exit "$rc"
}
trap cleanup EXIT
trap 'cleanup 130' INT
trap 'cleanup 143' TERM

acquire() {
  exec 9>>"$LOCKF" || { echo "win4-$NAME: cannot open the lock $LOCKF" >&2; exit 1; }
  while true; do
    if ! flock -n 9; then
      h=$(others | head -1)
      if [ "$REFUSE" = 1 ]; then
        echo "win4-$NAME: refused - the cards are held: ${h:-<another window, mid-claim>}" >&2
        exit 9
      fi
      echo "win4-$NAME: waiting for the cards - held by: ${h:-<another window, mid-claim>}"
      sleep "$WAIT_SECS"
      continue
    fi
    # the lock is ours: the check and the write are ONE step (the 12-06 fix), and it stays ours
    # for the whole window - a second window's flock -n fails until we are gone
    h=$(others)
    if [ -z "$h" ]; then
      printf '%s window %s\n' "$ME" "$(date '+%Y-%m-%d %H:%M %Z')" >> "$STATUS"
      CLAIMED=1
      echo "win4-$NAME: cards claimed"
      return 0
    fi
    if [ "$REFUSE" = 1 ]; then
      echo "win4-$NAME: refused - the cards are held: $(echo "$h" | head -1)" >&2
      exit 9
    fi
    echo "win4-$NAME: waiting for the cards - held by: $(echo "$h" | head -1)"
    flock -u 9
    sleep "$WAIT_SECS"
  done
}

release() {
  [ "$CLAIMED" = 1 ] || return 0
  CLAIMED=0
  local tmp="$STATUS.win4.$$"
  grep -vF "$ME" "$STATUS" > "$tmp" 2>/dev/null || : > "$tmp"
  cat "$tmp" > "$STATUS"          # the house way (tools/ik2/claim.sh): the inode stays
  rm -f "$tmp"
}

kill_servers() {                  # ONLY the pids this window recorded - never by port
  [ -s "$PIDF" ] || return 0
  local pid port
  while read -r pid port; do
    [ -n "${pid:-}" ] || continue
    kill -0 "$pid" 2>/dev/null || continue
    kill -TERM "$pid" 2>/dev/null && echo "win4-$NAME: test server pid $pid (:${port:-?}) sent TERM"
  done < "$PIDF"
  sleep 2
  while read -r pid port; do
    [ -n "${pid:-}" ] || continue
    kill -0 "$pid" 2>/dev/null || continue
    kill -KILL "$pid" 2>/dev/null && echo "win4-$NAME: test server pid $pid (:${port:-?}) sent KILL"
  done < "$PIDF"
}

win4_serve() {                    # win4_serve PORT -- CMD...: a test server (8091-8099), pid recorded
  local port=$1; shift
  [ "${1:-}" = "--" ] && shift
  case "$port" in
    809[1-9]) ;;
    *) echo "win4: test servers live on 8091-8099, not :$port" >&2; return 2 ;;
  esac
  "$@" &
  local pid=$!
  printf '%s %s\n' "$pid" "$port" >> "$PIDF"
  echo "win4-$NAME: test server pid $pid on :$port recorded"
}
export -f win4_serve 2>/dev/null || true

stop_swap() {
  if [ "$DRY" = 1 ]; then echo "win4-$NAME: (dry) $SWAP_UNIT stop skipped"; return 0; fi
  if systemctl is-active --quiet "$SWAP_UNIT"; then
    SWAP_WAS_ACTIVE=1
    sudo -n systemctl stop "$SWAP_UNIT" && echo "win4-$NAME: $SWAP_UNIT stopped for the window"
  else
    echo "win4-$NAME: $SWAP_UNIT is not running - nothing to stop"
  fi
}

start_swap() {
  [ "$SWAP_WAS_ACTIVE" = 1 ] || return 0
  if [ "$DRY" = 1 ]; then echo "win4-$NAME: (dry) $SWAP_UNIT start skipped"; return 0; fi
  sudo -n systemctl start "$SWAP_UNIT" && echo "win4-$NAME: $SWAP_UNIT started again"
}

lock_clocks() {
  if [ "$DRY" = 1 ]; then echo "win4-$NAME: (dry) clock lock skipped"; return 0; fi
  local cmd=${WIN_CLOCK_CMD:-sudo -n llm-gpu-clocks}
  # shellcheck disable=SC2086
  if $cmd lock; then CLOCK_LOCKED=1; echo "win4-$NAME: clocks locked"
  else echo "win4-$NAME: the clock lock failed - the run is NOT clock-locked" >&2; fi
}

unlock_clocks() {
  [ "$CLOCK_LOCKED" = 1 ] || return 0
  CLOCK_LOCKED=0
  local cmd=${WIN_CLOCK_CMD:-sudo -n llm-gpu-clocks}
  # shellcheck disable=SC2086
  $cmd unlock && echo "win4-$NAME: clocks restored"
}

acquire
stop_swap
lock_clocks

if [ "$#" -gt 0 ]; then
  "$@"
  exit $?                         # the EXIT trap gives the cards back with this status
else
  echo "win4-$NAME: holding the cards - end the window (Ctrl-C / SIGTERM) to give them back"
  while :; do sleep 3600 & wait $!; done
fi
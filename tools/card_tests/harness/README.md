# card harness (worktree copy - the live folder is the manager's, outside the repo)

`win4.sh` is the card window that takes the cards atomically: the CLAIM check and the write are
one step under `flock $GPU_STATUS_LOCK` (default `/tmp/gpu-status.lock`), held for the whole
window, so a second window started together either waits (naming the holder) or, with
`--refuse`, exits 9 naming the holder - the 12-06 incident (two windows, both passing the check)
cannot repeat. Its cleanup trap kills ONLY the 8091-8099 test servers THIS window started
(recorded pids in `$WIN_PIDFILE`, never by port), and the hold / llama-swap stop / clock lock /
restore behaviour of win.sh..win3.sh is kept. `--dry` runs the claim protocol with no
systemctl / clock / sudo call at all; `tools/card_tests/test_win4.py` covers it on CPU.
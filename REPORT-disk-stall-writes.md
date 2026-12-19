# REPORT - disk-stall-writes (issue #16 slow-SSD stalls, Saguaro 1.3.12)
Branch saguaro/q1-disk-stall-writes, base saguaro/q1-int-1312d. Agent commits 3a4c4d998, 3bb29840c, 346fe82e6, 4417282fb;
review + fixes 97e559d4e (Opus pass; this file written by the manager from its hand-back).

## What changed
1. Token count (serve/savings.py): Ledger.add() updates memory; one writer thread per ledger writes the file, coalesced
   (latest wins, at most every 5 s), atomic (tmp + replace). `done` no longer waits on the disk. set_price/set_live/reset
   go through the writer and wait for it. close() writes the rest at the stop (shutdown + atexit).
2. Server log (ServerLogTee, serve/server.py): write() only queues; one writer thread writes the file and the terminal in
   order and flushes per line.
3. Engine save writes (write_pacer.hpp, session_dir.cpp): the session folder's writer thread paces its own writes; requests'
   own writes and the stop's flush are not paced. SAGUARO_DIRTY_CAP_MB, default 512, 0 = off.
4. SAGUARO_DIRTY_CAP_MB in the generated env table (NEUTRAL).

## Review findings fixed (97e559d4e)
- F1 high: lines after the first drain were lost (the drain ended the writer) - a drain now waits on a marker, the writer stays up.
- F2 high: restarts (model switch, port change, update: os._exit) lost queued log lines and up to 5 s of counts -
  close_for_restart() closes the ledger and drains the log on every such path, and _restart_after_answer drains too.
- F3 medium: the log queue is capped at 16 MiB; past it a write is counted and dropped, the next line says how many; never blocks.
- F4 medium: flush() could block a request on a slow stdout file - now a no-op (the writer flushes per line).
- F5 low: a timed-out flush left _force set (coalescing ended) - reset in finally.
- F6 high: the cap did not bound the unwritten data across files (8 chats = 8 files) - every save write now kicks
  (SYNC_FILE_RANGE_WRITE); at the cap the writer waits on every file written since the last wait.
- F7 medium: macOS/non-Linux ran a blocking fsync every second - the kick is a no-op there (as on Windows), the wait is fsync.
- F8 low: NOMINMAX before windows.h; the test's unsetenv guarded on Windows.
- F9: docs/SETTINGS.md row, docs/USING.md "slow disk" bullet, CHANGELOG 1.3.12 line (slow-disk before/after still owed on a card).
- Not in scope: the Maya-family engines' save writers (GLM, DS4, Hy4, IK2, Ling, MM3, bg_writer.hpp) are not paced.

## The default on a fast NVMe (CPU-only write test, 32 x 64 MiB saves to 8 files, mangonel root NVMe, load avg 87 - noisy)
off: 2.40-4.40 s, peak Dirty 458-1604 MiB; cap 512 (default): 2.22-3.56 s, pacer 0.30-0.40 s, peak Dirty 0-7 MiB;
kicks only 2.82/8.49 s; cap 128 4.03 s. Cost ~0.15 s per GiB on the writer thread only (saves are write-behind by 120 s);
unwritten data stays under 10 MB instead of 0.5-1.6 GB.

## Tests (scratch/dsw-verify/)
serve/test_disk_stall_writes.py 11 OK (4 new); full serve suite 2081 OK (24 skipped); tools suite 3067, 3 failures not
from this branch (test_repo_tidy task files; test_rename_upstream RealTree x2); gen_env_switch_table --check rc 0; CUDA
sm_75 compile of session_dir.cpp + 5 test targets rc 0, 0 warnings; qfn conversation ctest 30/30; HIP syntax 91/91;
check_non_linux rc 0.

## Owed
The card check: 8 chats, --parallel 8, --session-dir on a slow or io.max-throttled disk, longest gap + tok/s before/after.

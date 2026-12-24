# tools/gate

## --hold-unloaded URL,MODEL,KEYFILE (PLAN-bench-hold-unloaded)

A fronting llama-swap can reload the model mid-measurement - a client request two minutes into a Q6_K A/B
reloaded production Qwen4 on mangonel 12-20 and every run then failed on "1.75 GiB free" - so the gate's
measuring runs (the plan names the G3 and p3_exit paths) take the optional `--hold-unloaded URL,MODEL,KEYFILE`:
before the measurement the gate takes the card hold (PLAN card-hold, `tools/card_hold.py`: while it lasts every
production start on the box refuses at once - llama-swap's load fails in a second instead of filling the cards;
the measurement's own servers pass it, its token rides in their environment; it ends with the gate's process)
and POSTs `URL/api/models/unload/MODEL`. There is no watcher any more (unloading again and again was never a
hold): at the end one read of `URL/running` - the model there (a production older than the card hold) is logged
with its time, unloaded, and the run is marked `"disturbed"` in the result JSON (`hold_unloaded`: the spec's
keyfile path, the flag, the events) so the verdict can drop or flag it; nothing is reloaded - the caller does
that. The API key is read from
KEYFILE and sent as the `x-api-key` header from the file - never on a command line, never in a URL, never in a
log line or the result JSON; a malformed spec or an unreadable keyfile refuses before any measurement. The
mechanism is `tools/gate/hold_unloaded.py` (pinned by `tools/gate/test_hold_unloaded.py` against a fake HTTP
server - no card, no real llama-swap), and `tools/p3_exit.py --hold-unloaded` rides it on its g3 check.
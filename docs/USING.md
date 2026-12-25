# Using it

Back to the [README](../README.md).

- **In the browser:** chat (kept in your browser, with search, pins and folders, per-chat instructions and
  thinking level, edit and regenerate, HTML previews), a live **Monitor** of the model and your hardware (down to
  what fills each GPU's memory), a context size and port you can change in Settings, and **Models**: every model
  set up on this machine, switching to another (Saguaro starts again with it) and each one's engine settings
  (context, GPUs, drafting, images, memory), saved into its `saguaro-<model>.json`.
- **Saved:** the sidebar's Saved line adds up what the model's own API (Qwen's, Qwen Cloud's, Thinking Machines',
  DeepSeek's, Z.ai's, MiniMax's, Tencent's, Inclusion AI's, Mistral's or Baidu's) would have charged for the same
  tokens - the prompt Saguaro reuses from its cache at the API's cached price, DeepSeek's peak hours at its peak
  price - kept per model
  in the install's one savings file, `var/state/token-savings.json` (every config of the install counts into it; the
  ledgers of the older locations are folded into it at the start). The
  prices ride with Saguaro (no network at default), and **Settings › Savings** can refresh them once a day from
  OpenRouter's public list - that sends nothing about you - or set any price of your own
  ([SETTINGS.md](SETTINGS.md#live-api-prices-live_prices-saguaro_live_prices---off-by-default)).
- **Your apps and coding agents:** an OpenAI-compatible API at `http://127.0.0.1:8080/v1`, and Anthropic's at
  `http://127.0.0.1:8080/v1/messages` (Claude Code: `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`; any model name a client sends that no installed model
  has - `claude-...`, `gpt-4o` - is answered by the loaded model). Tool calls are
  streamed as the model writes them, and a long prompt's reading progress too when a request asks for it
  (`"return_progress": true`). A web page served from another address can call it too once you allow its address
  (`"cors_origins"`, [SETUP.md](SETUP.md#web-pages-on-another-address)). Every route, field and answer code:
  below, and the Ollama-shaped model API in the same list.
- **Priority:** an API request can ask to run ahead of, or behind, the others - `"priority": "high" | "normal" |
  "low"` or the `X-Saguaro-Priority` header - so a person's question steps an agent's long answer aside at its next
  token and continues from exactly where it stopped. An `api_key` entry can also be an object that gives a key its
  own default level and a ceiling it cannot pass - `{"key": "...", "priority": "low", "max_priority": "low", "name":
  "agents"}` - so you hand an agent a low, capped key while your own key stays normal. The Monitor shows each
  request's level and, where its key has one, the key's name (never the key itself). And a conversation you are
  watching gets its own level from the page: the `H` / `N` / `L` control on the Monitor's Conversations row or in
  the chat's header beats what its requests ask, for its next turns - a request still waiting moves in the queue
  at once, an answer being written takes it at its next pause point or from its next turn where the engine cannot
  pause - and a key may not raise a conversation above its own ceiling. Details:
  [SETTINGS.md](SETTINGS.md).
- **Ranks:** a finer queue order than the three levels: a request can ask `"rank": 0-9` - the body field or the
  `X-Saguaro-Rank` header, the body winning (the Ollama routes `/api/chat` and `/api/generate` read the header
  only) - and waiting requests are ordered by rank, highest first; a waiting
  request's rank rises slowly the longer it waits, and rank 0 runs only while nothing else runs or waits. A key's
  `"max_rank"` and the run config's `"rank_ceiling"` cap what a request may ask: a higher ask is lowered, never
  refused; anything that is not an integer 0-9 is a 400. A request that names no rank
  takes its level's (high 8, normal 5, low 2, under the same ceiling); the levels keep their own step-aside
  behaviour. Running answers share speed by rank only with `SAGUARO_RANK_SHARE=1`.
  Details and an example: [SETTINGS.md](SETTINGS.md).
- **Responses API:** `/v1/responses` supports text/image conversations, streaming, function tool calls,
  schema-validated output, background tasks with cancellation/replay, and optional shared in-memory history
  (`store:true`, `previous_response_id`). Responses are not stored by default. Options and limits:
  [RESPONSES.md](RESPONSES.md).
- **Thinking:** a level you set in Settings or per request; the levels are the model's own (Off, Low, High or Max
  on GLM and DeepSeek, the others differ), and each model starts at its default.
- **Pictures:** attach one in the chat, or send image parts through either API. The image encoder runs on the
  model's first card by default; `--vision-gpu N` at the setup (the config's `"vision"` entry's `"gpu": N`) runs it
  on a card of your choice instead - [SETTINGS.md](SETTINGS.md).
- **From another device:** `./saguaro.sh --setup --host 0.0.0.0 --api-key <secret>`. Always set a key.
- **Tuning:** `./saguaro.sh --calibrate` tunes the engine to your hardware in 10-15 minutes. Every setting:
  [SETTINGS.md](SETTINGS.md).
- **Repeatable answers:** drafting proposes tokens and the verify step decides which are kept, so an answer with
  drafting on is near-identical to plain greedy's but not bit-identical: the verify window's width shifts the logits,
  and where two tokens nearly tie the pick can flip - a near-tie can differ run to run (measured 12-05: 1 token in
  200 differed with GLM's MTP block and 4 in 200 with DeepSeek's MTP, all at near-ties). For repeatable answers turn
  drafting off (`--drafting off`, or a request's `"spec": 1`) and keep the experts in VRAM
  (`SAGUARO_ELASTIC_SLOTS_GIVE=0`); the full recipe: [SETTINGS.md](SETTINGS.md#repeatable-answers).
- <a name="deepseek-engram-prompt-read-ahead"></a><a name="deepseek-conversations-kept"></a><a name="deepseek-loading-the-experts"></a>**Each model's own options** - GLM-5.3-Flash's several requests at once (`--parallel`), long contexts and DFlash2
  drafter; DeepSeek's kept conversations, expert loading and Engram read-ahead; MiniMax's thinking levels:
  [MODELS.md](MODELS.md).

## Holding your GPUs for other work

To keep Saguaro off your cards for a while (a game, a benchmark, another program's test), hold them:

    ./saguaro.sh --hold-cards "benchmarking ComfyUI" --for 2h          # or --until 19:30; --cards 0,1 for some only
    ./saguaro.sh --hold-status
    ./saguaro.sh --release-cards

While the hold lasts, every Saguaro start on the machine that would use a held card refuses at once, before it
touches a GPU: one line on stderr (`cards held for testing by <who> until <HH:MM>: <reason>`), exit code 75. That
counts for starts a model switcher makes too - behind llama-swap the load fails in a second with that line instead
of filling the cards. A server already running keeps running (stop or unload it first). While the cards are held
it does not start its engine again - not after its idle unload, not after the engine died, not for a context
reload - and it refuses a model switch or a settings restart up front: each request gets a 503 that names the hold,
and the model running stays as it is. The hold ends at its time (`--for`, default 2 h; `--until`; never more than
24 h), with `--release-cards`, or - when a tool took it for its own run - when that process ends, a killed one too.
An ended, expired or unreadable hold is ignored, and the start says so in its log.

Each hold is its own file, so two tests on different cards hold side by side and each ends only its own;
`--release-cards` without a token ends them all.

`--who NAME` says who holds them (default: user@host). The last line `--hold-cards` prints,
`SAGUARO_HOLD_TOKEN=...`, is for a script: Saguaro starts run with that variable set pass its own hold. Saguaro's
own test tools (the release gate, `--bench`, the card tests) take the hold themselves and give it back when they
end.

**Other programs a model switcher starts** (llama-swap's llama.cpp profiles, say) pass the same hold with
`tools/card_hold.py guard`: it runs the command only when no hold covers its cards, and otherwise exits 75 with the
hold's line:

    /bin/sh -c "exec python3 /path/to/saguaro/tools/card_hold.py guard --cards 3 -- env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 llama-server ..."

`--cards` names the GPUs (nvidia-smi's numbers), `--config X` takes them from a Saguaro config, and with neither
it reads `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` (unset: all GPUs). CUDA numbers the GPUs fastest first
unless `CUDA_DEVICE_ORDER=PCI_BUS_ID` is set, nvidia-smi by PCI bus: on a box with different GPUs set
`CUDA_DEVICE_ORDER=PCI_BUS_ID` for the guarded command so the `--cards` and `CUDA_VISIBLE_DEVICES` numbers name the
same cards (identical GPUs: the two orders agree). `card_hold.py check` gives the same
answer as an exit code for a shell line - put it before anything that touches the cards, such as a clock lock:
`python3 tools/card_hold.py check --config X || exit 75; <clock lock>; exec ./saguaro.sh --config X`.

**Under systemd**, give the unit `RestartPreventExitStatus=75` ([SETUP.md](SETUP.md)) so a held start is not
retried until systemd gives the unit up.

Where the holds are kept (`<token>.json`, one per hold):
- Linux: `/run/saguaro/cards.hold.d` once root has made `/run/saguaro`. The setup does that when it runs as root,
  and otherwise prints the step: a line `d /run/saguaro 1777 root root -` in `/etc/tmpfiles.d/saguaro.conf`, then
  `sudo systemd-tmpfiles --create /etc/tmpfiles.d/saguaro.conf`. Until then they are in `/tmp/saguaro/cards.hold.d`,
  where only your own holds and root's count.
- macOS: `/tmp/saguaro/cards.hold.d`.
- Windows: `%ProgramData%\Saguaro\cards.hold.d`.

`SAGUARO_HOLD_DIR` names another folder; every start and every holder must then see the same value.

When production does start, its log names who asked for it: the first request since the load, with its model,
address and `User-Agent` / `X-Title`.

## The HTTP API: every route

One server (serve/server.py) answers on one port - 8080 by default, `--port` for another. With an `api_key`
configured it asks for it on every route below except the page and its files (`/`, `/web/…`, `/fonts/…`) and
`GET /health`: send `Authorization: Bearer <key>` or `x-api-key: <key>`, and a request without a good one gets
401 `authentication_error`. An `OPTIONS` preflight is answered for `/v1/*` paths only, and only for an origin the
config's `cors_origins` lists ([SETUP.md](SETUP.md#web-pages-on-another-address)); any other web page's requests
are refused with 403, and the rows marked **own page** - the ones that change what every client gets - are
answered only for Saguaro's own page and only with an `application/json` body (else 415). Answers: 400
`invalid_request_error` naming what in the body could not be read, 404, 409 (busy, or refused while a supervisor
owns the models), 413 (a body over `SAGUARO_MAX_BODY_MIB`), 500 (a non-stream response whose run failed - GETting
a stored one that failed is a 200 of the stored body), and 503 with a `Retry-After` while the model loads,
switches models or updates. While a **loading** page's engine is still
starting, every route but the page's files and `/health` answers 503 `the model is loading`.

### The chat APIs

| Method | Path | What it is |
|---|---|---|
| POST | `/v1/chat/completions` | OpenAI Chat Completions; `stream: true` answers SSE chunks ended by `[DONE]` |
| POST | `/v1/responses` | OpenAI Responses (below; options and events: [RESPONSES.md](RESPONSES.md)) |
| GET | `/v1/responses/{id}` | a stored response, and its `/input_items` page (`after`, `limit` 1-100 default 20, `order` asc or desc default desc); `?stream=true` (+`starting_after`) replays a background run's events |
| DELETE | `/v1/responses/{id}` | forgets it: `{"id", "object": "response.deleted", "deleted": true}` |
| POST | `/v1/responses/{id}/cancel` | cancels a background response (400 for one that is not background) |
| POST | `/v1/messages` | Anthropic Messages (Claude Code); a `?beta=true` suffix is ignored; `stream: true` answers SSE events |

A stored response belongs to the key that created it (without a key: one shared `public` owner), and responses
are stored only when the request says `"store": true`.

**`/v1/chat/completions` reads:** `model` (checked on every answer path - `/v1/responses` and `/v1/messages` too,
and the Ollama `/api/chat` / `/api/generate`: the loaded model's own names are answered - its `/v1/models` id, its
config's stem, the model's name, an `"aliases"` one; a name for another installed model switches the server with
`load_by_name` on and is a 409 naming the loaded model with it off, pinned, or under a supervisor that owns the
switches; a name no installed model has is answered by the loaded model, supervised or not - so Claude Code, the
OpenAI SDKs and other tools can point at this server with whatever model name they send (`claude-...`, `gpt-4o`,
`default`; under llama-swap, its own id or alias for this model), each such name logged once (`[saguaro] model 'X' is
not installed here: answered by <loaded>`); the reply's `"model"` is always the model that answered - an installed
model is never answered by another, and every refusal logs one line naming the caller), `messages`
(`system` / `developer` / `user` / `assistant` / `tool`; content a string or parts - text plus `image_url`,
`input_image` or `video_url` ones; past `tool_calls`; a past `reasoning_content`), `tools` and `tool_choice`
(`"none"`, `"required"`, or a named function - the answer then starts with the call), `response_format`
(`json_object`, or `json_schema` with its schema - the answer is held and sent as its JSON alone),
`max_tokens` or `max_completion_tokens` (0 / -1: the rest of the context), `stream`, `return_progress` (with
`stream`: the chunks carry `"prompt_progress"` while the engine reads a long prompt), `stop` (one string or a
list), the thinking level as `reasoning_effort` or `reasoning: {"effort": ...}` or the vLLM form
`chat_template_kwargs: {"enable_thinking": false, "reasoning_effort": "low"}` - words `none, auto, low, medium,
high, xhigh or max`, DeepSeek also takes its 1-100 budget as a number -, the sampling fields `temperature`,
`top_p`, `top_k`, `min_p`, `seed`, `presence_penalty`, `frequency_penalty`, `repetition_penalty` (llama.cpp's
`repeat_penalty`), `penalty_last_n` (`repeat_last_n`), `logit_bias` (an engine that applies biases; a Qwen batch slot takes up to one entry per token id - a standing ban of a whole script included), `logprobs`
with `top_logprobs` 0-20 (an engine that reports them: the ones `/health`'s capabilities count), `ignore_eos`
(runs to `max_tokens`, [SETTINGS.md](SETTINGS.md#writing-to-max_tokens-ignore_eos)), `priority` (and the
`X-Saguaro-Priority` header, which a body field beats), `rank` (and the `X-Saguaro-Rank` header, which a body
field beats; an integer 0-9, the request's queue rank under its key's ceiling - [SETTINGS.md](SETTINGS.md)),
`max_wait_s` (and the `X-Saguaro-Max-Wait` header, which
a body field beats; the Ollama routes `/api/chat` and `/api/generate` read the header only: the seconds this request
may wait for its turn - when they run out the answer is a 503 whose code is `wait_expired`, one the client may retry;
without one a waiting request has no deadline, and its stream carries heartbeats saying what it waits for. It is not
a wait for a card another program holds: an unloaded model's load starts at once, and when it fails the answer is a
503 with the reason),
`loop_guard`, the lossy `turbo` extra-body field ([SETTINGS.md](SETTINGS.md)), and `strata_tune`: engine settings for
this request only, for A/B tests without a restart - on a layer split's QFN / Qwen4 engine `{"prefill_pipe": R}`
plans this prompt's chunks by R ([SETTINGS.md](SETTINGS.md), `--prefill-pipe`). A non-streaming answer that has
to wait for the model is padded with spaces before its JSON, so patient clients keep the connection.

`chat_template_kwargs` also takes `preserve_thinking` - which past answers' thinking the prompt keeps. `false`
leaves out every past turn's reasoning but the last user message's on and after, `"none"` every past turn's (for
very long agent runs); the default keeps it all, and with it the prompt's prefix, so the engine's cache holds.
Qwen4, Qwen3.x and Ling honour it through their own templates, and NemoChonk through the server's (its template has
no switch); the others (GLM-5.x, DeepSeek-V4.1, ERNIE-5.5-Flash, MiniMax-M3.1, Inkling 2, Muse Glimmer, Hy4-flash)
are never silent about an asked mode - one log line per run per mode names the model and the modes it honours, and
`/health` carries the list (`"preserve_thinking"`). A value that is neither true, false nor "none" is a 400.

```bash
curl -s localhost:8080/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -d '{"model": "glm-5.3-flash", "messages": [{"role": "user", "content": "Hi"}],
       "max_tokens": 200, "reasoning_effort": "high", "stream": true}'
```

**Waiting for a card another program holds.** A request that arrives while the model is unloaded asks the engine
for its memory plan (`--plan --settings-file <config> --json`, in the engine's own environment - the config's
cards) and compares, card by card, what the load MUST keep in VRAM on that card (its share of the weights, and
the picture encoder's loan on card 0) against the memory that card has free. Short - another program holds it -
no load is attempted (the game wins) and the request WAITS: heartbeats every second carrying
`"card in use by another program"`, and the load starts by itself when the memory frees. It is never refused
for that. The experts are never waited for: the planner puts them in VRAM only when there is room, so waiting
for them would make a healthy machine wait for ever. The free figure counts what this server's own engine gives
back - an idle unload's engine is gone but the driver may still list its memory - so only a *foreign* process
holds a card. Three things turn the wait off and go back to starting at once, as they always did: an engine
whose planner has no `--plan`, or whose plan carries no per-card figure; a card whose must-stay part is larger
than the card itself (the load's own warning speaks, it is never waited out); and a machine whose cards the
telemetry cannot read. Pictures, a load asked for from the Models page and Ollama's preloads cannot wait with
heartbeats and keep the 503 that names the reason.

**`/v1/messages` reads:** `model`, `system` (a string or text blocks), `messages` (text, `thinking`,
`tool_use` and `tool_result` blocks, images and videos as `source` blocks), `max_tokens` (0 / -1: the rest),
`stream`, `stop_sequences`, `temperature`, `top_p`, `top_k`, `seed`, `tools` (`name`, `description`,
`input_schema`) and `tool_choice` (`{"type": "none" | "any"}`, or `{"type": "tool", "name": ...}`), the thinking
as `thinking: {"type": "disabled"}` or `{"type": "enabled", "budget_tokens": N}` (under 2K of budget asks Low,
under 8K High, else Max) or `output_config: {"effort": "low" | "medium" | "high"}`, and `priority` /
`X-Saguaro-Priority`, `rank` / `X-Saguaro-Rank` like the OpenAI route.

```bash
curl -s localhost:8080/v1/messages -H "x-api-key: $KEY" \
  -d '{"model": "glm-5.3-flash", "max_tokens": 200, "stream": false,
       "messages": [{"role": "user", "content": "Hi"}],
       "thinking": {"type": "enabled", "budget_tokens": 4096}}'
```

**`/v1/responses` reads:** `input` (a string, or items - `message` with text/image parts, `reasoning`,
`function_call`, `function_call_output`), `instructions`, `tools` (function tools, `strict` accepted) with
`tool_choice` (`auto`, `none`, `required`, or naming a function) and `parallel_tool_calls`, `reasoning.effort`
(no `summary`: reasoning comes back as `reasoning_text`), `max_output_tokens`, `temperature`, `top_p`,
`top_logprobs` 0-20 (`include` is the other way to ask for those: `["message.output_text.logprobs"]`;
`["reasoning.encrypted_content"]` is accepted only with `reasoning.effort` `"none"`), `stream`, `store`,
`previous_response_id`, `background` (with `store: true`; then cancel and replay are above), `metadata` (16
string pairs), `prompt_cache_key`, `client_metadata`, `text` (JSON-schema-validated output), `truncation` (only
`disabled`), `service_tier` (only `auto` - OpenAI's billing tier, nothing like `priority`), `priority`, `rank` and
`turbo`. Any other field is a 400 that names it - the [RESPONSES.md](RESPONSES.md) list is what it takes.

```bash
curl -s localhost:8080/v1/responses -H "Authorization: Bearer $KEY" \
  -d '{"model": "glm-5.3-flash", "input": "Hi", "max_output_tokens": 200,
       "reasoning": {"effort": "high"}}'
```

### The page, status and model listing

| Method | Path | What it is |
|---|---|---|
| GET | `/` | the web app (open, no key) |
| GET | `/web/{name}` | the app's own files: styles, script, icons, manifest (open) |
| GET | `/web` | the manifest's old start URL: a 302 up to the page (open) |
| GET | `/fonts/{name}` | the app's Outfit fonts (open) |
| GET | `/health` | open: the model, its window, the chat defaults, capabilities - `updating` / `reloading` / `ok`; while the engine loads it answers 503 with the load's progress |
| GET | `/status` | the live request state and the log's tail |
| GET | `/metrics` | the last 12 requests (`?requests=all`: every kept one) |
| GET | `/metrics/turns` | the per-turn records, JSON, schema 1: `?since=<unix seconds>&limit=<n>` - see [Per-turn records](#per-turn-records) |
| GET | `/metrics/prometheus` | the same in Prometheus text |
| GET | `/v1/status` | what this server is and does, in llama.cpp's names (model, window, dialects, activity, the last request's timings) |
| GET | `/models` | the loaded model as OpenAI's list: id, `context_length`, modalities |
| GET | `/v1/models` | the same listing under its `/v1` name |
| GET | `/props` | llama.cpp's props: default generation params, slots, the chat template |
| GET | `/slots` | llama.cpp's slots: one row per parallel conversation |
| POST | `/slots/{id}` | with the key, llama.cpp's disk-session API: `id` is `0` or `auto`, `?action=save` or `?action=restore` and `{"filename": NAME}` write or read back the conversation the engine holds under `--slot-save-path` (a 501 without the flag, on an engine without session files, or with parallel requests - `--batch`; 503 while a request runs, the next request restarts a ended engine). The answer carries `n_saved` or `n_restored`, the bytes and the timing |
| GET | `/mcp` | the MCP servers, their state and tool count |
| GET | `/settings` | the shared defaults every client gets for what it leaves out |
| POST | `/settings` | **own page** sets them: `{"defaults": {...}}`, `{}` to clear |
| POST | `/tokenize` | llama.cpp's and vLLM's: ids of `content`/`prompt`, or of a `messages` prompt |
| POST | `/detokenize` | the text of `tokens` |
| POST | `/api/tokens` | the context meter: a chat request's prompt size, nothing run |
| GET | `/v1/strata/stream` | the web app's answer it reconnects to: `?id=`, `?from=` (chunk index) |
| POST | `/v1/strata/cancel` | **own page** stops such a running answer: `{"id": ...}` |
| POST | `/v1/cache/clear` | empties this server's conversation cache while the engine runs (off without `SAGUARO_CACHE_CLEAR_API=1`, a 501 naming it): the Conversations rows and the sessions' records go, a row with a turn running stays and is counted; the answer carries what was cleared, what stayed in flight and what the engine still held |

### Per-turn records

**The engine log's lines are not an interface.** Lines like `prompt N tokens = R reused + X read in T ms ...` are
prose for people; their wording changes between releases and some figures in them are the engine's view of one
leg of a turn (a turn moved into a batch slot reported only that slot's last leg). A script that wants a turn's
figures reads them here, from `GET /metrics/turns` (or the JSONL file below, or `saguaro-bench.json` for
`--bench`): one record per turn, the same fields for every model and engine.

`GET /metrics/turns` takes the key like `/metrics`. `?since=<unix seconds>` returns the records whose `time` is
after it (poll with the last `time` you saw), `&limit=<n>` the newest n of those (default 100). The server keeps the
last 1000 turns in memory (oldest dropped first); a restart starts empty. The answer:

```json
{"schema": 1, "now": 1796484042.5, "kept": 1000, "count": 1, "file": null,
 "turns": [{"schema": 1, "time": 1796484040.166, "end": 1796484042.170, "source": "server",
            "model": "qwen4-35b-a3b", "config": "/opt/llm/saguaro/configs/qwen4.json", "label": null,
            "request": 17, "conversation": 4, "slot": 1, "mode": "continue", "tier": "slot", "api": "openai",
            "prompt_tokens": 8192, "reused_tokens": 2048, "read_tokens": 6144, "read_ms": 6012.4,
            "queue_ms": 2.3, "restore_ms": 150.0, "first_token_ms": 6170.9,
            "generated_tokens": 256, "write_ms": 4650.2, "engine_generated": 256, "engine_write_ms": 4641.0,
            "drafts_offered": 300, "drafts_accepted": 270, "draft_acceptance": 0.9,
            "finish": "length", "error": null}]}
```

Every record carries every field; a figure the engine did not report is `null`, never a guess. Times are unix
seconds (`time`, `end`) or milliseconds (`*_ms`).

| Field | What it is |
|---|---|
| `schema` | 1. Fields may be added within a schema number; a renamed or re-meant field bumps it |
| `time` / `end` | when the request arrived at the server / when its turn ended |
| `source` | `server` (a served turn) or `bench` (a `--bench` measurement) |
| `model` / `config` | the model's API name and the config file the server (or `--bench`) ran |
| `label` | `--bench` only: which measurement (`decode 1`, `prompt 8K #2`, `parallel 2 #1` ...) |
| `request` / `conversation` | the server's request number and the Monitor's conversation id |
| `slot` | the batch slot the turn was admitted to (Qwen3.8-Flash-Next / Qwen4 `parallel`); `null`: none |
| `mode` / `tier` | the engine's placement report for the turn (Qwen4): `mode` is the conversation's - `continue` (the prompt continues the state the slot holds), `branch` (it diverges within it) or `new` (it continues nothing); `tier` is where the reused prefix came from as the placement saw it at intake - `slot` (the row's own held state served the prompt's start) or `none` (a fresh read). Both `null` for an engine that reports no placement |
| `api` | the request's dialect as the server marks it: `openai` (the `/v1` routes and the Ollama `/api` chat), `anthropic` (`/v1/messages`) or `web` (the app's own page); `null` when none was marked |
| `prompt_tokens` | the prompt's tokens |
| `reused_tokens` | the part the engine already held (the conversation cache, a saved conversation) |
| `read_tokens` | the tokens actually read for this turn (prompt less reused, or the engine's own count) |
| `read_ms` | the engine's own time for that read, staging left out; else its DONE's prompt time; else the server's clock from the engine taking the turn to the first token |
| `queue_ms` | arrival to the engine taking the turn (the server's queue, a slot's admission wait) |
| `restore_ms` | the engine's K/V staging time (a reused prefix copied in from RAM), when it reported one |
| `first_token_ms` | arrival to the first answer token |
| `generated_tokens` | the tokens the turn wrote, its end-of-turn token included (the usage's `completion_tokens`) |
| `write_ms` | first token to the end of the turn (the server's clock: `generated_tokens / write_ms` is the turn's writing speed) |
| `engine_generated` / `engine_write_ms` | the engine's own count and decode clock from its last DONE / BDONE: for a turn moved between the solo path and a batch slot they can cover only the last leg - use the two above (the engine log's `saguaro serve:` line of such a QFN turn says `1 generated in ... (the first token only: batch slot N writes the rest)`; its record has the whole answer) |
| `drafts_offered` / `drafts_accepted` / `draft_acceptance` | drafting: tokens guessed, kept, and the share kept; `null` when the engine reported none |
| `finish` | `stop`, `length`, `cancel`, `disconnect` or `error` |
| `error` | what ended the turn when `finish` is `error` (also a turn that failed before reaching the engine) |

**As a file:** `"turn_log": true` in the run config appends every record as one JSON line to
`<the engine log's name>-turns.jsonl` beside the engine log (`"turn_log": "/some/path.jsonl"`: there instead). Off
by default; the file only grows - rotate or delete it yourself.

### Ollama-shaped model API (on while `model_management` is on; 404 off, except `POST /api/show`, which answers either way)

Pulling, deleting and switching answer without a key only from this PC (403 to anyone else on the network);
the rest take the key like every other route.

| Method | Path | What it is |
|---|---|---|
| GET | `/api/version` | Ollama's version line (`0.0.0-maya`) |
| GET | `/api/tags` | every installed model, the running one marked |
| GET | `/api/ps` | the loaded model and when it unloads (`expires_at`), or `loading` / `unloaded` |
| GET | `/api/catalog` | what can be pulled, the pull's state, restart-on-update |
| GET | `/api/pull/status` | a running pull's progress (the Models page polls it) |
| POST | `/api/pull` | pulls `{"model": ...}`: NDJSON progress, `"detach": true` answers 202, `"stream": false` waits |
| POST | `/api/pull/cancel` | cancels the running pull |
| POST | `/api/show` | one model's settings and command (`"verbose": true` adds a delete's plan) |
| POST | `/api/delete` | deletes an installed model: `{"model": ...}` (409 while it is in use) |
| DELETE | `/api/delete` | the same delete (Ollama sends DELETE) |
| POST | `/api/chat` | Ollama's chat through the same pipeline: `messages` (content, base64 `images`, `tool_calls`), `options` (`temperature`, `top_p`, `top_k`, `min_p`, `seed`, penalties, `num_predict`, `stop`), `stream` (NDJSON default), `think: false`, `format: "json"` or a schema, `keep_alive` (0 unloads after) |
| POST | `/api/generate` | the same with `prompt` / `system` / `images` instead of `messages` |
| POST | `/models/load` | llama.cpp's load: starts the running model, or switches to another installed one (Saguaro starts again with it) |
| POST | `/models/unload` | llama.cpp's unload: 409 while a request runs or waits, 400 on an engine that cannot |
| GET | `/models/sse` | llama.cpp's live state, SSE, every few seconds: `loaded` / `loading` / `unloaded` |

```bash
curl -s localhost:8080/api/pull -d '{"model": "qwen3.8-flash-next:latest", "stream": false}'
```

### The dashboard's own controls (**own page**)

These change what every client gets - the web app drives them; a foreign page gets 403 and any content type but
JSON a 415. A GET reads the current state, a POST changes it; the settings ones answer 202 when a reload or
restart starts (`POST /api/port` answers 202 whenever it takes a valid port, whether or not the move restarts
anything). Under a supervisor (llama-swap) the POSTs that would restart, move or rewrite - `/api/context`,
`/api/port`, `/api/network`, `/api/turbo`, `/api/update`, `/api/models/settings|switch|delete|leftovers`
(and the model API's `/api/pull` and `/api/delete` above) - answer 409 and say to change
models there; every other row answers normally.

| Method | Path | What it is |
|---|---|---|
| GET | `/api/context` | the context size's range, cost and reload state |
| POST | `/api/context` | `{"max_context": N}` - 202, the model reloads |
| GET | `/api/port` | where the server listens, and whether a new port applies at once |
| POST | `/api/port` | `{"port": N}` - moves the server |
| GET | `/api/network` | the client networks answered (`allow`) and the low-priority idle grace |
| POST | `/api/network` | sets `allow` and/or `priority_idle_s` |
| GET | `/api/thinking-budget` | the engine's thinking-token reserve |
| POST | `/api/thinking-budget` | `{"budget": N}` changes it |
| GET | `/api/turbo` | the Turbo button: on/off and what it would change |
| POST | `/api/turbo` | `{"on": true|false}` |
| GET | `/api/turbo/options` | the live per-request Turbo: the model's `drop`/`skip`, whether Skip is supported |
| POST | `/api/turbo/options` | `{"turbo": {"drop": N, "skip": "off"|"ssd"|"ram"}}` or `{"turbo": null}` |
| GET | `/api/quality` | the "Speed and accuracy" page: the rounding and Turbo table with this server's values and card class |
| GET | `/api/models` | the Models page: every config, the running one, each one's engine settings |
| POST | `/api/models/settings` | edits a model's settings (`"dry_run": true` previews) |
| POST | `/api/models/switch` | `{"file": ...}` - switches; Saguaro starts again with it |
| POST | `/api/models/delete` | deletes a config and its files (`dry_run`, `files`, `then`) |
| POST | `/api/models/leftovers` | removes an orphaned model's files (`{"path": ...}`) |
| GET | `/api/savings` | the sidebar's Saved, per model |
| POST | `/api/savings/reset` | clears every model's count |
| POST | `/api/savings/prices` | `{"model": ..., "price": {"input", "cached", "output"} or null}` - `null` is the built-in price |
| POST | `/api/savings/live` | `{"live": true|false}`: OpenRouter's prices, or the shipped table |
| GET | `/api/update` | the latest release (6 h cache, `?force=1` asks now) and whether this folder can update |
| POST | `/api/update` | starts the update - 202 |
| GET | `/api/report` | the Copy report: everything an issue needs, secrets left out (text) |
| POST | `/api/conversations/{id}/priority` | the Monitor's H/N/L for one conversation: `{"priority": "high"|"normal"|"low"}` (404 for an id not in the cache) |

### While the model loads or a start failed

The same port answers from the first second, before the engine is up: the page and its files, `GET /health`
(503 with the load's progress, `failed` when the start failed), and during a model switch `/models`,
`/v1/models` (the model being loaded, status `loading`) and the three chat routes (503 naming the model and
`Retry-After: 5`). Everything else answers 503 `the model is loading`.

| Method | Path | What it is |
|---|---|---|
| POST | `/api/last-good/start` | the failed page's button: start again with the last good config |
| POST | `/api/load-again` | the crash page's button: start this config over |

## Saved conversations

Qwen3.8-Flash-Next and Qwen4-35B-A3B keep conversations as they work: the running ones in a RAM cache, and the
ones that leave it (another conversation takes their slot, RAM runs short) written to the install's session
folder (`var/models/<model>/sessions`, `--session-dir`) so a returning conversation is read back from its file
instead of its whole prompt being read again. `./saguaro.sh --setup --session-saves on|evict|off` chooses when
they reach the disk, written into the config (issue #6):

- **on** (the default): every finished turn is appended to the conversation's session file (`SAGUARO_TURN_SAVE`).
  The most writing of the three - a long chat's file grows with every turn - and the file is always up to date:
  whatever the engine kept saved comes back from it.
- **evict**: a conversation is written only when it leaves the RAM/VRAM cache and at the exit
  (`SAGUARO_TURN_SAVE=0`). Far less written - the folder holds one save per conversation instead of one per turn -
  and a returning conversation still restores fast from that file. What `on`'s per-turn appends buy is lost: an
  engine that died instead of exiting ends with the file at its last eviction or exit, and the turns since are
  re-read from the prompt.
- **off**: nothing is saved (`--session-dir-gib 0`): the folder is not opened, nothing is written at turns,
  evictions or the exit - conversations live in RAM only.

What each mode costs: after a restart or a model switch every conversation is read again - from its file with
`on`/`evict`, from its prompt with `off`, where nothing was saved and nothing is saved at shutdown either; and
with more conversations than the cache holds, an evicted one comes back by re-reading its whole prompt - minutes
at 100K+ tokens - instead of a disk restore (`off`; `on`/`evict` restore it from its file). `evict` writes far
less than `on` and still restores fast. The folder's size cap stays `--session-dir-gib N` (64; `auto`: the disk
alone decides); every setting: [SETTINGS.md](SETTINGS.md).

### Disk writes

How much the folder writes and how to change it. The baseline is `--session-saves on`: every
finished turn appends to its conversation's session file - state (~118 MB at the Qwen4-35B geometry), the newest
checkpoint (~118 MB) and the K/V delta of the turn - which on a server with 12 busy agent conversations adds up to
~1.3-1.6 TiB a day. The switches below (the Qwen engines: all off by default - today's
behaviour there; the write-behind delay is on by default - 120 s - on the Maya engines, the section's last
paragraph; each a row of [SETTINGS.md](SETTINGS.md)) trade writes against the re-read time a dropped save costs. The
figures come from replaying synthetic traffic of that server's shape:

| policy | switch | writes vs today (replay, synthetic) | what it costs |
|---|---|---|---|
| write-behind delay | `SAGUARO_TURN_SAVE_DELAY_S=120` | ~30% | a conversation that goes on or away within 120 s pays its next save's re-read once - the chat shape the delay serves; agent bursts minutes apart still land |
| save on eviction only | `--session-saves evict` | ~13% | an engine that dies instead of exiting loses the turns since the last eviction |
| minimum length | `SAGUARO_TURN_SAVE_MIN_TOKENS=N` | traffic-shaped | a conversation under N tokens re-reads its prompt until it grows past N |
| daily write budget | `SAGUARO_WRITE_BUDGET_GIB=G` | caps the day at G GiB | past the budget the oldest queued turn save goes and new ones are refused (turn saves only; parks, compactions and the exit save write as usual) |
| exit save off | `SAGUARO_EXIT_SAVE=0` | the shutdown's writes back | a conversation whose last turn was not saved re-reads its prompt after a restart |

Since 1.3.6 the default is `SAGUARO_TURN_SAVE_DELAY_S=120`: replaying a week of that server's real logs puts it at ~19% of the
writes of saving every turn, and the card A/B (12 conversations x 3 turns) measured returning turns no slower (first token
1.23 s median vs 1.48 s). `SAGUARO_TURN_SAVE_DELAY_S=0` goes back to saving every turn at once.

What else to pick, per workload:

- **many agents on one server** (12 slots, bursts of turns with long pauses between): the delay is the lever
  (their bursts return within seconds-to-minutes; ~30% of today at 120 s on the replay), plus
  `SAGUARO_CKPT_LIVE_REUSE=1` (off by default: the file already holds the previous turn's end state as its live
  state - reusing it saves up to ~half of the state-driven writes) and `SAGUARO_WRITE_BUDGET_GIB` as the hard
  cap. Keep the checkpoints at the code default unless the engine's own `sess_event=ckpt_use` counts (rewind /
  disk_live / disk_ckpt / slot_grid - which checkpoint kind each restore actually used) show the traffic needs
  `SAGUARO_CKPT_SPREAD`.
- **a single chat user** (returns in seconds, regenerates and edits often): `SAGUARO_TURN_SAVE_DELAY_S` plus
  `SAGUARO_TURN_SAVE_MIN_TOKENS` (short exchanges re-read fast anyway) and - on a fast-restart box -
  `SAGUARO_EXIT_SAVE=0`; the cost is the crash window: the turns since the last landed save re-read.
- **a small PC** (16/32 GB): `--session-saves evict` (one save per conversation instead of one per turn) with a
  modest `SAGUARO_WRITE_BUDGET_GIB`; keep the exit save on - on a small box it is the durable write that survives
  an unclean end.
- **a slow disk for the session folder** (a SATA SSD, a USB drive): `SAGUARO_DIRTY_CAP_MB` (512 by default; the
  settings key `dirty_cap_mb` does the same) keeps the
  saves' unwritten data from piling up past what the disk takes - the folder's writer waits for the disk instead of
  the server's own small writes (its log, the token count) waiting behind gigabytes of it, which stalled every chat
  for up to ~30 s in issue #16's 8-chat run. A smaller value bounds it tighter; `0` leaves it to the kernel.

These switches are the Qwen engines' (engines/qfn): the session-dir machinery lives in `engines/qfn/src/core`
(`session_dir.cpp`, `session_log.cpp`). The other engines (GLM/DS4, Hy4, IK2, Ling, MM3) have their own save
paths (`saguaro/program/restore.hpp`, `bg_writer.hpp`) and do not use SessionDir - the write-behind delay is the one
switch ported onto those paths (1.3.6: default 120 there, one parse in `saguaro/program/bg_writer.hpp`): their saves
are whole files, so a queued save is dropped when the conversation goes on and the engine can serve it from RAM
(DS4's slot hand-back, IK2's unpark, Ling's points the conversation goes past), and a chat that comes back has its
queued write urged instead of dropped (GLM, Hy4, MM3 - the file is the only copy there; Hy4's writer sorts its
queue by due so the urged write jumps ahead, but GLM's and MM3's writers are FIFO - beside another slot's
still-delayed write a returning chat can wait out that write's remaining delay, bounded by the delay itself); an
engine that ends never waits out the delay. The other switches (minimum length, the write budget, the exit save off) stay Qwen-only -
porting them means porting the folder's policy layer, which none of the other engines shares today.

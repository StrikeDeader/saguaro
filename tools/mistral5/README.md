# NemoChonk's chat template and the Tekken tokenizer

`chat_template.jinja` is the pack's own template (Mistral-style): the bos mark (`<s>`), `[SYSTEM_PROMPT]`
blocks, `[AVAILABLE_TOOLS]` with the tools' JSON and `[MODEL_SETTINGS]{"reasoning_effort": ...}` (or
`{"json_schema": ..., "reasoning_effort": ...}`) before the first `[INST]` turn, the assistant's reasoning
inside `[THINK] ... [/THINK]`, its tool calls as `[TOOL_CALLS]name[ARGS]{json}` (several calls written whole,
one after another), `[TOOL_RESULTS]` for tool messages, and the EOS (`</s>`) after every assistant turn (none
after a turn carrying `prefix`, the server's prefill continuation).  `serve/mistral5_encoding.py` renders it in
Python; `serve/test_mistral5_encoding.py` checks the port against this jinja case for case.

**Provenance (read this).**  This is the published pack's own template, byte for byte: the
`tokenizer.chat_template` key of NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf, read by the manager from the pack
on 2026-12-22 (4959 bytes, sha256
4cd6d842cba2a13e460a2049cc8ced4a0dfcae4daf37648e20240170dc368986; the pack at /opt/llm is outside this
worktree, so the read is the manager's - PLAN.md's MANAGER note).  It replaces the 17947-byte blob this tree
carried as NemoChonk's "official" template since v1.2.23 (commit 00d97d20a,
`tools/nemochonk/chat_template.jinja`, blob a28f9322, sha256 2ad40121..., identical through v1.2.29).  That
blob was NOT the published pack's template: it carries the same marks but a different body - it reads
`response_format` (the published template takes `json_schema` directly), and it adds a default system
message, the `developer` role, role-order validation, a same-role aggregation pass, a trailing-image reorder
and empty-conversation refusals that the published template does not have, and it refuses an unknown effort
in different words.  Whether it came from an older pack revision, the other NemoChonk geometry, or was
authored as a superset cannot be told from this worktree - the published GGUF is the authority, and it is now
the pin.  (It also replaced the v15-spec pin this family was first written against; PLAN-nc-chat-format: the
pack's real template is Mistral-style - `[INST] / [THINK] / [TOOL_CALLS] ... [ARGS]` - and the v15 pin's
detection would not fire on it.)  The fixture's tokenizer ids still stand as fixture ids: the release's
GGUF vocabulary replaces them (the server resolves the marks through the loaded tokenizer either way;
`[THINK]` / `[/THINK]` are single tokens 34 / 35 in the pack's own vocabulary).

A tokenizer folder for `saguaro-mistral5` takes this template:

    python tools/strata_tokenizer.py --gguf <first shard> --out <folder> --chat-template tools/mistral5/chat_template.jinja

The model's files are under Mistral 5's licence (the release's own; see ref/LICENSE-mistral5.md's analysis in
ref/PLAN-nemochonk.md section 2).  `tools/test_mistral5_tokenizer.py` checks the tokenizer path (the GGUF's
vocab and merges with the `tekken` pre-tokenizer, and `tekken.json`); `serve/test_mistral5_encoding.py` the
template and the answer parser.
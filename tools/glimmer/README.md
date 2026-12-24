# Muse Glimmer's chat template and generation config

`chat_template.jinja` is copied unchanged from meta-models/Muse-Glimmer-1.5-30B at revision `4bc2b4050e6e`
(the ATEM template; sha256 `ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3`, line endings
normalized).  The GGUFs (meta-models/Muse-Glimmer-1.5-30B-GGUF, rev `916bf4e6737f`) carry the identical template
in their metadata - checked byte for byte.  `generation_config.json` is the same repo's at the same revision:
do_sample, temperature 1.0, top_p 0.95, top_k 64, eos 200001 / 200008.

A tokenizer folder for the model host (`saguaro-model`; its config's `"tokenizer": "gguf"` extracts the same
folder from the pack itself) takes this template:

    python tools/strata_tokenizer.py --gguf <first shard> --out <folder> --chat-template tools/glimmer/chat_template.jinja

The model's files are Apache-2.0 (the model's own licence; see the page).  `serve/test_glimmer_encoding.py`
checks that `serve/glimmer_encoding.py` renders the template identically to this jinja at every reasoning
effort, with tools, namespace and deferred tools, and multi-message turns, and that the server reads the
model's ATEM answers; `tools/test_glimmer_tokenizer.py` checks the tokenizer path (the GGUF's vocab and merges
with the `inkling2` pre-tokenizer).
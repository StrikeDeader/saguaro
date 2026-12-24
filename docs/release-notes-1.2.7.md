Based on Project Maya v1.1.88. 1.2.6 with one fix - update recommended if you run Qwen3.8-Flash-Next with several
conversations at once (`--batch` slots, as the setup writes them on a multi-GPU PC).

**Fix**
- **Qwen3.8-Flash-Next no longer stalls under several conversations with drafting:** when one conversation's K/V
  grew in host memory while another's step was still waiting to commit its drafted tokens, the waiting step lost
  its commit and the engine logged `verify: a deferred window lost its commit graph`. On a 4x Tesla T4 serving four
  coding agents that came 28 times in 40 minutes, and the last one left the engine running on one card at
  0.1-0.3 tokens/s until it was reloaded. The waiting step now prepares its commit again when it finds it gone.

**Setup and upgrade notes**
- Update as usual - the page's Settings > About and updates, or `git pull` then `./setup.sh` (Windows:
  `START-SAGUARO.bat`): only the Qwen3.8-Flash-Next engine recompiles, and no model is downloaded again.

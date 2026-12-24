---
name: "Test report"
about: "A release run on your machine - what you tested, and what it did (docs/TESTING.md)"
title: "[test] "
---

<!-- Fill what you ran and paste, do not paraphrase: the files' last lines, first errors, card lines.
     Attach saguaro-report.txt (from `./saguaro.sh --report`, Windows: `START-SAGUARO.bat --report`):
     it holds your hardware, your setup and the engine's speed lines, and never an API key. Never add one. -->

**Saguaro version** (the report names it): 

**Model, quant, context the setup chose**: 

- [ ] `--report` run and attached (`saguaro-report.txt`)
- [ ] `--bench` per model - writing / reading, drafting as set (`saguaro-bench.txt`, in the report)
- [ ] a long conversation or document near the chosen context (Qwen4 sets its K/V aside up front - a card can run short there)
- [ ] one picture question (a screenshot or photo)
- [ ] my usual client, tool calls and thinking on - client: 
- [ ] something failed - pasted below

**The long one**: what context was set, what you handed it, how far it got:

**The client**: what it did right, what it did not:

**When something failed** - the setup's lines (`maya-setup.log`) or the engine log's last ~20 lines
(`saguaro-<model>.log` beside the config), or the kill on a low-RAM box (`journalctl -b | grep -i systemd-oomd`):

```

```

<details>
<summary><b>Windows</b> (only if this is a Windows install)</summary>

`START-SAGUARO.bat --check` in a fresh window - it names the Visual Studio, the CUDA toolkit and the driver:

```

```

If the engine does not compile - the FIRST errors from `build-engine.log` in the Saguaro folder:

```

```

Page file: `--check` recommends ______ , the machine has ______ (a too-small page file keeps the pinned tier
small and leaves experts on the SSD - `docs/WINDOWS.md`).

</details>

<details>
<summary><b>Mixed cards</b> (only if the cards differ)</summary>

The engine log's per-card lines at load: which card a one-GPU model took, each card's arch path, the split
sizes a layer split gave each card:

```

```

</details>

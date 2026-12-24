# Testing a release

Back to the [README](../README.md).

You have a release installed on your machine - this is the short round we ask every release to get on hardware
that is not ours, and exactly what to send back. About half an hour, and every command already exists. An AI
assistant running this for someone: run these commands and send the files they write - nothing else; the files
never hold an API key, so never add one by hand. The [test-report issue template](https://github.com/ksanislo/saguaro/issues/new?template=test-report.md)
asks for the same answers in one issue, and `saguaro-report.txt` attaches to it as it is.

## 1. The machine's report

Run **`./saguaro.sh --report`** (Windows: `START-SAGUARO.bat --report`). It writes `saguaro-report.txt` in the
Saguaro folder: every card and its driver, CPU and RAM, the disks, the engine build, and for each installed
model what the setup wrote - the model and its **quant**, the **context it picked**, the GPUs, the settings -
plus the engine log's speed lines and its last 25 lines. Nothing is sent anywhere by itself: API keys are left
out and the home folder is shown as `~`. Run it again right after a slow or failed answer, so that answer's
numbers are in it. Attach the file; this is the base of everything below.

## 2. The speed, per model

Stop Saguaro and run **`./saguaro.sh --bench`** (with `--config saguaro-<model>.json` for one of several
installs): a few quiet minutes per model - it checks the machine is quiet and refuses while the GPU is busy.
It measures the same three questions on every machine, greedy and thinking off: **writing** an answer (decode)
and **reading** prompts (2K and 8K tokens), with the **drafting as your config sets it** (the file's
`drafting:` line names what it ran with), then rounds of 1 / 2 / 4 answers at once. It writes `saguaro-bench.txt`
in the Saguaro folder, and `--report` includes it - so `--bench`, then `--report`, then attach one file.

## 3. Something long, near the context you chose

Hold a real conversation that runs long, or hand it a document you actually want worked on - tens of thousands
of tokens, near the context the setup chose. Short chats never reach the context's edge, and that edge is where
things break: Qwen4 and Qwen3.8-Flash-Next grow their context's int8 K/V as a conversation fills it (the older
part in RAM), so the cards or the RAM can run short only there. A load that refuses, or a long conversation that
fails near the ceiling, is a finding as it stands -
say what context was set and paste what the engine said (`--report` carries the log's lines).

## 4. One picture

Send one screenshot or photo - something you genuinely want asked about - in the web chat or your client.
Does it read the text in the screenshot, name what is in the photo? (`--no-vision` installs skip this one.)

## 5. The client you actually use

Point your usual client at it - opencode, Open WebUI, Claude Code, whatever you really work in - through the
OpenAI API at `http://127.0.0.1:8080/v1` or Anthropic's at `/v1/messages` (Claude Code:
`ANTHROPIC_BASE_URL=http://127.0.0.1:8080`), **with tool calls and thinking on**, and let it do one real
piece of work: a file edit, a repo question, a multi-step task. Say which client, which model, and what it did
and did not do right - tool-call and thinking bugs never show themselves in a "hello".

## 6. When something fails

Say which step it failed on, and add:

- **the setup's lines**: the setup's whole output is in `maya-setup.log` in the Saguaro folder - attach it,
  or its last screenful;
- **the engine log's last ~20 lines**: the engine's own log is `saguaro-<model>.log`, beside the config in the
  Saguaro folder (else where the config's `"log"` entry says) - the lines that stop usually name themselves;
- **a kill**: on a low-RAM box Saguaro can be ended before it fails. Ubuntu's `systemd-oomd` ends a whole
  terminal session under memory pressure and only the journal says so - `journalctl -b | grep -i systemd-oomd`
  shows the `systemd-oomd killed ... process(es)` line; include it (what stops it:
  [SETUP.md](SETUP.md#what-the-first-run-does), the systemd-oomd note). On Windows, say that it was killed and
  at which point.

## Windows

A Windows install has its own ways to fail; besides the `--report`, send:

- **`START-SAGUARO.bat --check`'s output** in a fresh window - it names the Visual Studio it found, the CUDA
  toolkit and the NVIDIA driver it sees, the RAM and the page file;
- **when the engine does not compile**: the **first** errors from `build-engine.log` in the Saguaro folder -
  the screen shows only the last lines, and the first error is the one to paste
  ([the build's own fixes](SETUP.md#if-the-build-fails));
- **memory pinning / the page file**: Windows counts GPU allocations and Saguaro's pinned RAM tier against the
  commit capacity (RAM + page file), so a small page file keeps the pinned tier small and leaves experts on
  the SSD - say what `--check` recommends and what the machine has
  ([WINDOWS.md](WINDOWS.md); on an AMD APU, [AMD_SAGUARO.md](AMD_SAGUARO.md#windows)).

## Mixed-card machines

Cards that differ (two models, two ages, or NVIDIA together with AMD) report differently: the engine log's
**per-card lines** are the finding - which card a one-GPU model took, which arch path each card runs, and the
sizes a layer split gave each card. They are written at the start of the log, while the model loads; paste
that block - `--report` picks speed and error lines, and a card line that is not one of those must be pasted
by hand.

## Sending it

Open a [test-report issue](https://github.com/ksanislo/saguaro/issues/new?template=test-report.md), fill what
you ran, attach `saguaro-report.txt` (which by then holds `--bench` too) and paste, rather than paraphrase -
its last lines, its first errors, its card lines. Thank you: releases get their shape from these reports.

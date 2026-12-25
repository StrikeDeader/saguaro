# Trying Saguaro on a card we have not tested

For people who want to run Saguaro on an NVIDIA or AMD card that is not in our test table - a Tesla T40, an RTX 2080 Ti
(11 or 22 GB), anything else - and tell us how it went. Two screens: what to check before, how to set up, what to send
back. Every command on this page exists and the setup installs nothing system-wide. Linux x86-64; on Windows
[WINDOWS.md](WINDOWS.md), on a Mac [METAL.md](METAL.md). Back to the [README](../README.md).

## 1. Before: will my card work?

Judge the card by its generation (its compute capability) and its memory, not its name - we have not measured every
card, and a name tells us nothing we did not measure. Run:

```sh
nvidia-smi
```

and read the card's name, driver version and memory. Then the rules, from [MODELS.md](MODELS.md) and
[SETUP.md](SETUP.md#what-you-need):

- **Qwen4-35B-A3B - the model to start with - runs on the widest range**: NVIDIA compute capability 6.0 or newer
  (Pascal: a Tesla P40, a GTX 10; a Tesla P100 - also 6.0 - is accepted, with its own FP16 kernels, but no P100 has
  run Qwen4 for us yet and the setup says so loudly) with 8 GB of VRAM or more, or one AMD RDNA 3 / 4 GPU of 8 GB or
  more (the quant ladder's smallest row; `--setup --preview` shows yours); one card plus RAM, or its layers split over
  up to four NVIDIA cards. Measured on a Tesla T4 (16 GB), a Tesla P40 (24 GB), an RX 9070 XT (16 GB) and an Apple
  M2 Max ([SPEEDS.md](SPEEDS.md)).
- The others ask more: Qwen3.8-Flash-Next wants one card of 16 GB or more (and ~96 GB of RAM); GLM-5.3-Flash,
  DeepSeek and MiniMax want a big memory pool; MiniMax and Hy4-Flash need compute capability 7.0 or newer.
- So: an RTX 2080 Ti is Turing generation (compute capability 7.5) - the same generation as the Tesla T4 we measure on
  - and its 11 GB and 22 GB versions fall in the setup's small-card rows. A Tesla T40: we will not guess its numbers;
  `nvidia-smi` prints them - compute capability 6.0 or newer and 8 GB or more, and Qwen4 runs.

The authority is the setup, not this page: **`./saguaro.sh --check`** checks the PC and prints the layout it would
write for your cards, or the reason it does not fit. It also names anything missing (driver, CUDA toolkit, compiler)
with the exact command to get it.

- **Driver and toolkit**: the NVIDIA driver, a CUDA 12.x or 13.x toolkit (13 works for RTX 20 and newer, not for the
  V100 or Pascal), g++ and Python 3.10+ - the setup checks all of these and prints the command for anything missing.
- **Power and cooling, passive cards**: Tesla-class datacenter cards have no fan of their own - they are built for a
  server's airflow. In a desktop case, make sure a fan blows across the card, and watch its temperature under load
  (section 4). The card's power cap still applies, so even locking the clocks (section 3) cannot overheat it.
- **Disk**: a fast NVMe SSD, not a hard disk: 22.3-59.4 GB for Qwen4-35B-A3B by its quant, plus the 1.1 GB picture
  encoder.
- **RAM**: more RAM keeps more of the model close and is faster - the experts a card does not hold run from RAM. The
  default quant (UD-Q4_K_XL) wants RAM for those experts, its 11.5 GB n-gram table and 8 GB to spare; with less RAM the
  setup recommends a smaller row (a 6 GB row runs a filled 64K context; the PC wants 10 GB of RAM, 16 GB for a 256K
  context). `--setup --preview` shows which rows fit.

## 2. Look first, then set up

Look without changing anything:

```sh
./saguaro.sh --setup --preview
```

It walks the setup's own screens - every question from the first to the last - and says what the setup **would** do
("would download X ...", "would write ...", "would build ...") instead of doing it: nothing is changed, and at the end a
summary shows what would have been chosen, why, and the config it would have written. (`--preview-pc NAME` pretends
other hardware - `--preview-pc list` shows the table - and `--preview --all-text` prints every model's menu at once.)

Then the real setup:

```sh
./saguaro.sh          # a fresh clone: checks the PC, fetches the model, builds, starts
./saguaro.sh --setup  # or on an install that is already set up, to re-ask everything
```

Start with **Qwen4-35B-A3B** (`--model qwen4-35b-a3b`, or pick it in the menu). Why this one: it runs on the widest
range of cards (section 1), it is measured on every machine in our test table, its quant menu has one row per card size
so a small card gets a quant that fits, and a card that cannot hold every expert keeps the rest in RAM - so one modest
card plus plenty of RAM is enough. On a PC of 64 GB of RAM or less the setup offers it first anyway.

## 3. Several cards

**Clocks.** A Tesla T4 idles its clock down while it waits its turn in a layer split: on Hy4-Flash over 4x Tesla T4 the
box wrote 7.6 tokens/s with the clocks unlocked and 15.4 with them locked. When the cards are T4-class the setup says
so and prints the exact line; for any card, read its own maximum and lock it:

```sh
nvidia-smi -q -d CLOCK                  # the card's maximum clock ("Max Clocks")
sudo nvidia-smi -lgc <max>,<max>        # lock them (a Tesla T4: 1590,1590 - the setup prints this)
sudo nvidia-smi -rgc                    # undo: back to the driver's own behaviour
```

The power cap still applies, so this cannot overheat the cards.

**Cards that cannot copy to each other.** Saguaro's multi-card layouts move data between the cards. Where a pair of
cards can read each other's memory directly (P2P), that is fast; where they cannot, the engine copies through system
memory and measures at load which transport is faster - it still works, it is just a little slower across the cards.
See what your box does with:

```sh
nvidia-smi topo -p2p r                  # OK = direct, NS = not supported; the setup reads this same table
```

Send us that output too - it says whether a slow split is your hardware or a bug.

## 4. What to send

With the model installed and asked at least once:

- **`nvidia-smi`** - the plain output: every card, its driver, its memory.
- **`./saguaro.sh --report`** - writes `saguaro-report.txt` in the Saguaro folder: every card and its driver, the CPU
  and RAM, the disks, the engine build, what the setup wrote for each model, and the engine log's speed lines and its
  last 25 lines. Nothing is sent anywhere by itself: API keys are left out and your home folder shows as `~`. Run it
  right after a slow or a failed answer, so that answer's numbers are in it. It does not carry the P2P table or the
  clock state - those two commands above, by hand.
- **The speeds, one command**: stop Saguaro (Ctrl+C), then **`./saguaro.sh --bench`** - a few quiet minutes; it writes
  `saguaro-bench.txt`: reading a 2K prompt (short) and an 8K prompt (long), and writing 256-token answers, on your
  cards. Run `--report` after it and the bench comes along in the one file.
- **Temperature under load**: while a long answer is being written, run **`nvidia-smi dmon`** in another terminal - one
  line per card per second (busy %, clocks, power, temperature) - and send what it shows at the busiest moment.

The setup's whole output is in `saguaro-setup.log` in the Saguaro folder; the engine's own log is `saguaro-<model>.log`
beside its config (`saguaro-<model>.json`). On a failure, paste the last ~20 lines of the engine log, not the whole
file.

**Before posting, remove the private parts:**

- `saguaro-report.txt` is safe to attach as it is - no API key, and the home folder shown as `~`.
- Do **not** attach the config `saguaro-<model>.json`: it can hold your `api_key`.
- Do **not** paste the whole engine log or `saguaro-setup.log` - they can hold your prompts and your file paths. The last
  lines and the first errors are enough.
- Check a screenshot or photo shows nothing of a conversation you would not publish.

## 5. Going back, or removing it

- **Stop**: Ctrl+C in the terminal that started it - the server and the engine end together (any other way of ending
  it works too).
- **Clocks**: if you locked them, `sudo nvidia-smi -rgc` puts them back.
- **A model**: the dashboard's Models page deletes an installed model and its files; or by hand, delete the model's
  folder under the models directory (default `../saguaro-data/models`, or wherever `--models-dir` pointed) and the
  config `saguaro-<model>.json`.
- **Saguaro itself**: delete the Saguaro folder. Nothing was installed system-wide - the only things left outside it
  are the driver, the CUDA toolkit and the compiler the setup asked for, which other programs use too.
- If you stopped `systemd-oomd` for a run (a note in [SETUP.md](SETUP.md#what-the-first-run-does)), it starts again at

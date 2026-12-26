<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/banner-dark.svg">
    <img src="docs/media/banner-light.svg" width="640" alt="Saguaro - big MoE models on the GPUs you already have">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/ksanislo/saguaro/releases"><img src="https://img.shields.io/github/v/release/ksanislo/saguaro?color=f2643c" alt="release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-e8508a" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/NVIDIA-CUDA-76b900" alt="NVIDIA CUDA">
  <img src="https://img.shields.io/badge/AMD-ROCm-ed1c24" alt="AMD ROCm">
  <img src="https://img.shields.io/badge/Apple-Metal-999999" alt="Apple Metal">
</p>

<p align="center">
  <a href="docs/models/glm-5.3-flash.md">GLM-5.3-Flash</a> · <a href="docs/models/deepseek-v4.1-flash.md">DeepSeek-V4.1-Flash</a> · <a href="docs/models/minimax-m3.1-flash.md">MiniMax-M3.1-Flash</a> · <a href="docs/models/qwen3.8-flash-next.md">Qwen3.8-Flash-Next</a> · <a href="docs/models/qwen4-35b-a3b.md">Qwen4-35B-A3B</a> · <a href="docs/models/hy4-flash.md">Hy4-Flash</a> · <a href="docs/models/inkling-2-mini.md">Inkling 2 Mini</a> · <a href="docs/models/ling-3.2-air.md">Ling-3.2-air</a> · <a href="docs/models/ernie-5.5-flash.md">ERNIE-5.5-Flash</a> · <a href="docs/models/nemochonk.md">NemoChonk Nano</a> · <a href="docs/models/glimmer.md">Muse Glimmer 1.5 30B</a><br>
  One gaming GPU or a multi-card server: what doesn't fit on the cards runs from RAM and SSD. Your AI, fully local.
</p>

<br>

| **Fits the machine you have** | **Elastic memory** |
| :-- | :-- |
| The setup measures your GPUs, RAM and SSD and picks the model, quant and layout. NVIDIA and AMD are equals, with kernels tuned for each. | Experts live in VRAM, then RAM, then NVMe, and move as you chat. Context you don't use costs nothing - up to 1M tokens. |
| **Serves many at once** | **Works with your tools** |
| Built for multi-user serving: several conversations decode together, each with its own priority (your chat goes first, background agents yield), and every one is saved and resumed where it left off. One model, a whole team or a fleet of agents, as many at once as your memory holds. | Web chat, a live Monitor in the browser and the terminal, and OpenAI- and Anthropic-compatible APIs with tool calls, so the clients and agents you already use connect as they are. |

## Quick start

```sh
git clone https://github.com/ksanislo/saguaro.git && cd saguaro
./saguaro.sh          # checks the PC, fetches the model files, builds, starts
```

Then open **http://127.0.0.1:8080**. Windows: `START-SAGUARO.bat` ([Windows guide](docs/WINDOWS.md)). Options: [setup guide](docs/SETUP.md).

## Tested on

| | 4x Tesla T4 | RX 9070 XT | Tesla P40 | Apple M2 Max |
| :-- | :-: | :-: | :-: | :-: |
| <a href="docs/models/qwen3.8-flash-next.md">Qwen3.8-Flash-Next</a> | ✓ | ✓ | ✓ | ✓ |
| <a href="docs/models/inkling-2-mini.md">Inkling 2 Mini</a> | ✓ | ✓ | ✓ | ✓ |
| <a href="docs/models/glm-5.3-flash.md">GLM-5.3-Flash</a> | ✓ | ✓ | | ✓ |
| <a href="docs/models/deepseek-v4.1-flash.md">DeepSeek-V4.1-Flash</a> · <a href="docs/models/minimax-m3.1-flash.md">MiniMax-M3.1-Flash</a> | ✓ | ✓ | | |
| <a href="docs/models/hy4-flash.md">Hy4-Flash</a> | ✓ | ✓ | | |
| <a href="docs/models/ling-3.2-air.md">Ling-3.2-air</a> | ✓ | ✓ | ✓ | |
| <a href="docs/models/ernie-5.5-flash.md">ERNIE-5.5-Flash</a> | | ✓ | | |
| <a href="docs/models/qwen4-35b-a3b.md">Qwen4-35B-A3B</a> | ✓ | ✓ | ✓ | ✓ |
| <a href="docs/models/nemochonk.md">NemoChonk Nano</a> | ✓ | | | |
| <a href="docs/models/glimmer.md">Muse Glimmer 1.5 30B</a> | ✓ | ✓ | ✓ | ✓ |

<sub>On the Mac, the setup menu does not offer Muse Glimmer yet.<br>Our test machines, run before every release; an empty cell means not verified yet, not that it won't run - how fast each one runs each model: **[Speeds](docs/SPEEDS.md)**. The engines also build for other NVIDIA and AMD cards and Windows -
see [what you need](docs/SETUP.md#what-you-need) and the [models](docs/MODELS.md). Have one of these machines and a new release: [here is what to test and send](docs/TESTING.md).</sub>

<details>
<summary><b>See it run</b> - <code>./saguaro.sh monitor</code> on the 4x T4</summary>

<img src="docs/media/monitor-4xT4.svg" width="860" alt="./saguaro.sh monitor on 4x Tesla T4: eight agent chats writing at 121.6 tokens/s in total">

<sub>A real moment, not staged: four coding agents working on Saguaro itself, Qwen3.8-Flash-Next UD-Q4_K_XL on 4x Tesla T4 (PCIe Gen3), 12-02.</sub>

</details>

---

<p align="center">
  <a href="docs/USING.md">Using it</a> ·
  <a href="docs/MODELS.md">Models</a> ·
  <a href="docs/SPEEDS.md">Speeds</a> ·
  <a href="docs/BENCHMARKS.md">Benchmarks</a> ·
  <a href="docs/SETUP.md">Setup</a> ·
  <a href="docs/SETTINGS.md">Settings</a> ·
  <a href="docs/TUNING.md">Tuning</a> ·
  <a href="docs/FEATURES.md">Features</a> ·
  <a href="docs/AMD_SAGUARO.md">AMD</a> ·
  <a href="docs/WINDOWS.md">Windows</a> ·
  <a href="docs/METAL.md">Mac</a> ·
  <a href="docs/TROUBLESHOOTING.md">Help</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

<p align="center"><sub>
  MIT licensed; each model keeps its own licence. Notices: <a href="NOTICE.md">NOTICE.md</a>.
</sub></p>

<details>
<summary><sub>Full credits and licences</sub></summary>

- **Engine lineage: [Strata](https://github.com/Niko1221/Strata)** (MIT License, Copyright (c) 2026 Niko1221 and the
  Strata contributors): the engine started from Strata's and was rewritten for GLM-5.3-Flash (the expert tiers across
  VRAM, RAM and SSD, the layer split, MTP decoding), and its server and dashboard grew from Strata's; `engines/qfn` is
  Strata's current Qwen engine. **And on
  [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT License, Copyright (c) 2023-2026 The ggml
  authors): the quantization formats, the CPU dot products and the prompt path's MMQ kernels, built from a pinned
  commit (`third_party/ggml/LICENSE`).
- **Started from [Strata](https://github.com/Niko1221/Strata)** (MIT License, Copyright (c) 2026 Niko1221 and the Strata
  contributors).
- **EXL3 support** follows [exllamav3](https://github.com/turboderp-org/exllamav3)'s format, codebooks, CPU expert
  kernel and tensor-core decoding of a tile (MIT License, Copyright (c) 2025 Turboderp;
  `third_party/exllamav3/LICENSE`).
  **The DFlash2 drafter's
  forward** follows [beellama.cpp](https://github.com/Anbeeld/beellama.cpp)'s (MIT License, Copyright (c) 2023-2026
  The ggml authors, Anbeeld; `third_party/beellama.cpp/LICENSE`).
- The models: [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) by zai-org (MIT); the quants and the
  image encoder file are made from zai-org's released weights and keep its license.
  [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) by DeepSeek (MIT); the
  quant, its Engram tables and the drafter are made from DeepSeek's released weights and keep its license; the vision
  tower comes from DeepSeek's checkpoint, the GGUF option from
  [unsloth's GGUFs](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF), the EXL3 options are
  LibertAIDAI's ([2.9](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw) and
  [3.5 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw)). The optional DFlash2 drafter
  ([GLM-5.3-Flash-DFlash2-GGUF](https://huggingface.co/Anbeeld/GLM-5.3-Flash-DFlash2-GGUF) by Anbeeld) is CC BY-NC-ND
  4.0, non-commercial use only, and is downloaded only when you choose it.
  [Qwen3.8-Flash-Next](https://huggingface.co/Qwen) by the Qwen team (CYBER-FROST's GGUF): Qwen
  Community License 1.0 ([LICENSE.qwen-community-1.0](LICENSE.qwen-community-1.0)); Qwen4-35B-A3B's optional DMTP
  block drafter ([Piggy12/Qwen4-35B-A3B-dmtp](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp)) is Apache-2.0 and
  is downloaded only when you choose it (`--setup --draft dmtp`). MiniMax M3.1 under its Community
  License ([LICENSE.minimax-m31](LICENSE.minimax-m31)).
  [Hy4-Flash](https://huggingface.co/tencent/Hy4-flash) by Tencent (its GGUF quants): Tencent Hy
  License ([LICENSE.hy4-flash](LICENSE.hy4-flash));
  [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) by Thinking Machines
  ([unsloth's GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)): Apache 2.0. Their
  engines, `saguaro-hy4` and `saguaro-ik2`, are built here for Turing cards and AVX1 CPUs.
  [NemoChonk Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) by Mistral AI: Mistral 5 Ecosystem
  Open-Weight License ([LICENSE.mistral5](LICENSE.mistral5)).
  [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) by Meta: Apache 2.0 with the Muse
  Glimmer Usage Policy.
- The dashboard's font: Outfit (SIL Open Font License 1.1, `serve/web/fonts/OFL.txt`); its icons:
  [Lucide](https://lucide.dev) (ISC License, `serve/web/LICENSE.lucide.txt`); its UI library:
  [Preact](https://preactjs.com) (MIT License) with [htm](https://github.com/developit/htm) (Apache License 2.0),
  bundled in `serve/web/preact.js` with their notices.
- Saguaro is open source under the [MIT License](LICENSE); third-party notices in [LICENSES/THIRD-PARTY](LICENSES/THIRD-PARTY).

</details>

# Strata with faster Inkling kernels for Volta and Turing

This is a fork of [Niko1221/Strata](https://github.com/Niko1221/Strata). It adds CUDA kernels to the Inkling 2 Mini engine
(`strata-inkling`) for the Tesla V100 / Titan V (sm_70) and the Tesla T4 / RTX 20 series (sm_75). The outputs are bit-identical to
Strata main, and they are faster:

- **Prompt reading (prefill): up to +28%** on a V100 (2,094 -> 2,685 tok/s at 2K tokens; +13% at 128K). T4: +22% at 8K.
- **Decode: +10 to 15%** on a V100 without a drafter, **+12 to 34%** with the DFlash 2 drafter (90 -> 120 tok/s at 512 tokens).

![Inkling 2 Mini on Strata, V100: prefill and decode, ours vs main](docs/volta/strata-volta-v100.png)

**The full sweep behind the chart** (Tesla V100-PCIE-32GB, SQ-20, tok/s, `strata-inkling --bench`, main = `8db8753`):

| Tokens | Prefill main | Prefill ours | Gain | Decode main | Decode ours | Gain | Drafted main | Drafted ours | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1,569 | 1,991 | +27% | 56.0 | 64.4 | +15% | 89.8 | 120.3 | +34% |
| 2K | 2,094 | 2,685 | +28% | 55.2 | 63.3 | +15% | 100.0 | 130.6 | +30% |
| 4K | 2,024 | 2,558 | +26% | 54.8 | 62.7 | +15% | 121.2 | 153.3 | +26% |
| 8K | 1,957 | 2,452 | +25% | 53.7 | 61.5 | +15% | 117.3 | 146.6 | +25% |
| 16K | 1,857 | 2,290 | +23% | 51.9 | 59.3 | +14% | 77.9 | 99.8 | +28% |
| 32K | 1,692 | 2,040 | +21% | 48.8 | 55.1 | +13% | 88.3 | 107.9 | +22% |
| 64K | 1,406 | 1,648 | +17% | 43.8 | 49.0 | +12% | 61.4 | 73.9 | +20% |
| 128K | 1,044 | 1,183 | +13% | 36.4 | 39.9 | +10% | 53.4 | 59.7 | +12% |

- Tokens: the prompt length; decode runs at that context.
- Prefill: `--gen 128`, DFlash 2 on, mean of 3 interleaved runs (2 at 64K, 1 at 128K).
- Decode: `--gen 512`, `--draft off` (one token at a time), mean of 2 interleaved runs (1 at 128K).
- Drafted: the same with DFlash 2 forced (`STRATA_INK_DFLASH2_FORCE=1`). It depends on the generated text, so it is not smooth in context; main and ours move together.
- Every run: [docs/volta/prefill.tsv](docs/volta/prefill.tsv), [docs/volta/decode.tsv](docs/volta/decode.tsv).

The kernels are proposed upstream: issue [#7516](https://github.com/Niko1221/Strata/issues/7516), PRs
[#7517](https://github.com/Niko1221/Strata/pull/7517) (prefill) and [#7518](https://github.com/Niko1221/Strata/pull/7518) (decode).
If they are merged, a normal Strata update gives you all of this and you can ignore this fork.

**Branches:** `volta` (this page) = `volta-decode` + this README. `volta-decode` holds both PRs, `volta-prefill-moe` the first one.
All are on Strata main `8db8753`.

## What changes

| Kernel | Used on | Speeds up | Switch back to main's kernel |
| --- | --- | --- | --- |
| `k_ink_moe_wmma_f16_bn128` (prefill experts) | sm_70, sm_75 | prefill | `STRATA_INK_WMMA_BN128=0` |
| `k_ink_moe_gu_dec_h` / `k_ink_moe_dn_dec_h` (decode experts) | sm_70, sm_75 | decode, drafted verify | `STRATA_INK_DMOE=0` |
| `k_ink_screen_pass1_multiM_h` (LM-head screen) | sm_70 | decode, drafted verify | `STRATA_INK_SCREEN_H=0` |
| `k_ink_gemv_multi_bf16_ps` / `_mlp` (verify GEMV) | sm_70 | drafted verify | `STRATA_INK_GEMV_PS=0`, `STRATA_INK_GEMV_MLP=0` |

Every other card runs exactly what main runs (the check is per device). Only the Inkling engine changes: the Qwen and Hy4
engines, the server and the app are main's.

Why the drafted decode gains more: the kernels do not change what the drafter proposes or what is accepted (same numbers, same
tokens). A drafted step verifies several tokens at once, which is where the new kernels gain the most, so each step is cheaper.

## Our setup

| | |
| --- | --- |
| GPU | Tesla V100-PCIE-32GB, stock clocks, driver 580 |
| OS, toolchain | Ubuntu 24.04, CUDA 12.9, GCC 11.5 as the host compiler |
| Model | [Inkling-2-Mini-SQv2-20.strata](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) + Vision-v2 |
| Drafter | DFlash 2 ([incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) `model.safetensors`, saved beside the pack as `dflash2.safetensors`) |
| Server | Strata v0.2.23 `terminal/` (`python -m serve.server --engine strata`) |
| Serving | 2 slots x 262,144 context, KV cache `k8v8`, DFlash 2 on, vision on |

Also validated on a Tesla T4 (CUDA 13.0, GCC 13.3). AMD (HIP) builds are byte-identical to main's: the changed files are not
compiled for HIP.

## Build

Needs CUDA 12 (CUDA 13 cannot build for Volta) and, for the speeds above, GCC 11 as the host compiler, like Strata's own release
engine. A GCC 13 build had the same GPU kernel times but decoded about 3% slower on the V100.

```bash
git clone -b volta https://github.com/realugbun/Strata && cd Strata
cmake -S engine -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70-real \
  -DCMAKE_C_COMPILER=gcc-11 -DCMAKE_CXX_COMPILER=g++-11 -DCMAKE_CUDA_HOST_COMPILER=g++-11
cmake --build build --target strata-inkling -j
# -> build/src/inkling2/strata-inkling
```

T4 / RTX 20: `-DCMAKE_CUDA_ARCHITECTURES=75`, without `-DSTRATA_EXPERIMENTAL_SM60=ON` (CUDA 13 works there).

## Run

The engine needs the CUDA 12 runtime libraries (`libcudart`, `libcublas`, `libcublasLt`): put your toolkit's `lib64` (or the
folder of an installed Strata CUDA 12 Inkling engine) on `LD_LIBRARY_PATH`.

**Benchmark** (the command behind the chart; put `dflash2.safetensors` beside the pack):

```bash
STRATA_INK_DFLASH2_FORCE=1 ./build/src/inkling2/strata-inkling --bench --native Inkling-2-Mini-SQv2-20.strata --prompt-len 8192 --gen 512
# add --draft off (and drop the FORCE) for decode without the drafter
```

**Serve.** The Strata server starts whatever engine the run config's `exe` names. The easy way: set up Inkling 2 Mini with Strata as
usual (it downloads the pack, the drafter and the tokenizer and writes a run config), then point that config's `exe` at the built
`strata-inkling` (back the config up first: setup can rewrite the fields it owns). Ours, with paths shortened:

```json
{
  "arch": "inkling2_loop",
  "exe": "/opt/strata-volta/strata-inkling",
  "args": ["--native", "/models/Inkling-2-Mini-SQv2-20.strata",
           "--vision", "/models/Inkling-2-Mini-Vision-v2.strata",
           "--max-context", "262144", "--parallel", "2", "--kv", "k8v8", "--draft", "auto"],
  "model_name": "inkling-2-mini",
  "tokenizer": "/models/tokenizer"
}
```

We start the server by hand:

```bash
cd terminal
STRATA_INK_DFLASH2_FORCE=1 LD_LIBRARY_PATH=/path/to/cuda-12/libs \
  python -m serve.server --engine strata --config /path/to/config.json --host 0.0.0.0 --port 8080
```

`STRATA_INK_DFLASH2_FORCE=1` keeps DFlash 2 loaded where the engine's memory estimate would leave it out (on a 32 GB V100 it fits).

## Check that it matches main

- `ink_sm7x_parity` (CMake `-DSTRATA_INK_PARITY_SM7X=ON`, target `ink_sm7x_parity`) runs the new and old kernels on the same data
  and compares every value: `PASS: 40 of 40 checks equal` on the V100 and the T4.
- KLD against a build of main: `INK_DUMP_CHUNK=<c> strata-inkling --dump-ref ref.bin ...` with main, then `--kld-eval ref.bin`
  with this build. Ours: KLD 0.000000, top-1 100%, chunks 2048 / 16 / 1, code and prose.
- A card that holds part of the model in RAM picks a cold-expert lane with a timing probe at start, and the CPU lane rounds
  differently by design. Compare such cards with `STRATA_INK_EXACT=1` on both builds.

Full method and results: the PRs.

**Not tested:** other Volta / Turing cards (Titan V, V100-SXM2, RTX 20, Quadro RTX), sm_72, multi-GPU and layer split, Windows,
more than 2 slots.

_AI-assisted: this work was prepared with AI assistance and reviewed by me. Every measurement was made on real hardware (Tesla
V100-PCIE-32GB, Tesla T4) and can be reproduced with the commands given._

---

<sub>The upstream Strata README follows, unchanged.</sub>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## Models

We recommend **ISTA-DASLab first**, then **Unsloth** and other providers, where a compatible model fits.

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Pack | Your RAM | Graphics card |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 or 16 GiB |
| **SQ-96** | 96 GiB | 8 or 12 GiB |
| **SQ-128** | 128 GiB | 8 or 12 GiB |

The number in the name is the RAM the pack is made for.

[Hy4-Flash packs on Hugging Face](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

[Model guide and compatibility](docs/QWEN36.md).

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Ornith-1.5-35B-A3B</b></summary>

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

[Sizes and setup](docs/MODELS.md#ornith-15-35b-a3b).

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

<sub>Files: `Strata-0.2.23-windows-x64-setup.exe` · `Strata-0.2.23-linux-x86_64.AppImage` · `Strata-0.2.23-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **AMD Radeon RX 7700 / 7800 / 7900, RX 9060 / 9070, AI PRO R9700** | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6800 / 6900 · experimental** | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **Intel Arc · Linux** | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** | [Mac setup](docs/MAC.md) |
| **AMD Ryzen AI Max · Strix Halo** | [Strix Halo setup](docs/STRIX_HALO.md) |
| **NVIDIA DGX Spark · Linux** | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/bisonbet"><img src="https://images.weserv.nl/?url=github.com/bisonbet.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="bisonbet" title="bisonbet"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).


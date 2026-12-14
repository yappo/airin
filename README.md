<p align="center">
  <img src="Assets/Brand/airin-logo.png" alt="Airin — A fast, responsive AI agent optimized for MacBook Air." width="626">
</p>

<h3 align="center">A fast, responsive AI agent optimized for MacBook Air.</h3>

[日本語](README.ja.md)

## The story behind the name and icon

<img src="Assets/Brand/airin-icon.png" alt="Airin’s blue Nambu cast-iron wind chime with a pale yellow paper strip" align="right" width="124">

The “Air” in MacBook Air and Apple’s Metal, which powers Airin’s AI computations, brought to mind a Nambu cast-iron wind chime ringing in the breeze.

**Air + Rin**

“Air” suggested the wind, and “Metal” suggested the material of the chime. In Japanese, a wind chime is a *fūrin* (風鈴). The *rin* in Airin comes from the second character, 鈴, meaning “bell.”

**AI + Rin**

Split Airin before the “r” and you get “AI” and “rin.” Whether you’re asking for a code fix or planning tomorrow’s schedule, you’re talking to an AI on the Mac you use every day. That sense of familiarity is echoed in the Japanese word for neighbor, *rinjin* (隣人). Its first character, 隣, is pronounced *rin*, just like 鈴 in *fūrin*.

**Air + In**

From interpreting your question to generating an answer, Airin does the work on your Mac. The “in” that follows “Air” in Airin is the “in” of “AI in your Mac.”

## Overview

Airin is a local AI assistant for Apple silicon Macs. Open a folder to explore code, make changes and run tests. Start a chat without a folder to draft a reply or organize notes.

Airin runs [Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) on your Mac using Swift and Metal. Once set up, it works offline. Web searches and connections to other services are optional.

## Get started

Airin requires **macOS 27** and was tested on an M4 MacBook Air with 32 GB of unified memory. At first launch, choose an existing model folder or download the model separately (**35.2 GB**).

- [Install Airin and set up the model](docs/setup.md)
- [Try your first project or chat](docs/guide.md)
- [Model settings, permissions and skills](docs/settings.md)
- [Web access and connectors](docs/connections.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Command-line usage and development](docs/development.md)
- [M4 MacBook Air benchmarks](docs/benchmarks.md)

[MIT License](LICENSE) · The model and third-party libraries have their own licenses.

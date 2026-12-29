<div align=center>
<img src="https://github.com/lllyasviel/Fooocus/assets/19834515/483fb86d-c9a2-4c20-997c-46dafc124f25">
</div>

# Fooocus

## Revive changes (phase 1, SDXL refresh)

This fork modernizes Fooocus while keeping the same simple "type a prompt, press Generate" workflow. Phase 2 (Flux via GGUF and newer model families) is planned but not included yet.

**Models / presets** (all download links checked, hosted on Hugging Face):

| Preset | Checkpoint | License |
|---|---|---|
| default, lcm, lightning | [Juggernaut XL Ragnarok](https://huggingface.co/Kandoo/Juggernaut-XL-Ragnarok) (by KandooAI, "the last SDXL Juggernaut") | CreativeML OpenRAIL-M |
| realistic | [RealVisXL V5.0 (fp16)](https://huggingface.co/SG161222/RealVisXL_V5.0) | OpenRAIL++ |
| anime | [WAI Illustrious SDXL v17](https://huggingface.co/LyliaEngine/waiIllustriousSDXL_v170) | CDLA-Permissive-2.0 |
| animagine (new) | [Animagine XL 4.0](https://huggingface.co/cagliostrolab/animagine-xl-4.0) | OpenRAIL++ |
| noobai (new) | [NoobAI-XL 1.1](https://huggingface.co/Laxhar/noobai-XL-1.1) | Fair AI Public License 1.0-SD |
| juggernaut_v9 (new) | [Juggernaut XL v9](https://huggingface.co/RunDiffusion/Juggernaut-XL-v9) | CreativeML OpenRAIL-M |
| pony_v6, sai, playground_v2.5 | unchanged | see model pages |

If you already have an older default model (e.g. Juggernaut XL v8), Fooocus keeps using it instead of downloading the new one, unless you start with `--always-download-new-model`.

**Dependencies**
* PyTorch 2.11.0 + torchvision 0.26.0, CUDA 12.8 wheels by default (works on RTX 30/40 and RTX 50 cards; override with the `TORCH_INDEX_URL` env var).
* transformers 4.57.6 (last 4.x), tokenizers 0.22.2, safetensors 0.7.0, accelerate 1.12.0, onnxruntime 1.23.2, pygit2 1.19.1, and other refreshed pins.
* Gradio stays at 3.41.2 because the Fooocus UI patches Gradio internals; a compatibility fix makes it work with current FastAPI/Starlette (fixes `TypeError: unhashable type: 'dict'`).
* numpy stays on 1.26.4 and Pillow on 10.4.0 (required by Gradio 3.41.2 / compiled extras).
* Python 3.10, 3.11 and 3.12.

**Performance / memory (aimed at 6 GB laptop GPUs)**
* PyTorch SDPA attention is used by default on GPUs when xformers is not installed.
* `--always-offload-from-vram` now really frees VRAM (upstream PR #3263).
* VAE tiling already kicks in automatically on out-of-memory; fp8 weight storage is available via `--unet-in-fp8-e4m3fn` (optional, test quality first).

**Models**
* Any SDXL-family checkpoint works (SDXL, Pony, Illustrious, NoobAI). The Models tab shows the detected type of the selected base model. SD 1.5 is still only supported as a refiner.

**Face consistency**
* New **Keep this face** checkbox under the prompt. Upload a face (or pick a saved one) and generations keep that face, using the existing Fooocus FaceSwap (IP-Adapter Face) engine. **Face strength** controls how strongly it is applied.
* **Save face** stores the reference image, the cropped face and (after first use) the face embedding under `faces/<name>/`. Pick saved faces from the **Saved faces** dropdown.

**Bug fixes ported from open upstream PRs** (thanks to their authors): Starlette/Gradio template fix (#4173), safe metadata parsing with `ast.literal_eval` instead of `eval` (#4207), quoted metadata values (#4226), fit-mode resize padding (#4235), offload fix (#3263). Also credits to the community forks [RuinedFooocus](https://github.com/runew0lf/RuinedFooocus) and [FooocusPlus](https://github.com/DavidDragonsage/FooocusPlus), which showed modern dependency stacks working with the Fooocus UI, and to [mashb1t](https://github.com/mashb1t) for maintaining Fooocus.

**Face tags (Facebook-style)**
* A collapsible **Face tags** panel under the gallery. After each generation, and when you upload an image to an image input, faces are detected on the CPU with the RetinaFace model Fooocus already uses for FaceSwap. The image is shown with numbered boxes.
* If a face matches a saved face in your face library, its name is shown as a tag, with a **Correct to** dropdown to fix it. Otherwise the row asks **Who's this?** with a name box and **Save face**, which stores the face crop in `faces/<name>/`. **Use this face** turns on *Keep this face* with that face.
* Face matching uses OpenCV's SFace recognition model (Apache-2.0, about 37 MB). The repo has no recognition model of its own, so this one is downloaded once on first use into `models/face_recognition/`. The cosine similarity threshold is 0.363, OpenCV's recommended value.
* The **Auto-detect faces** checkbox in the panel turns it off. Detection runs after generation finishes, in a separate step, so it does not change generation itself.

**System meters**
* A compact row above the preview shows CPU %, RAM used/total, GPU name, GPU utilization % and VRAM used/total, refreshed every 1.5 s. GPU stats come from NVML (`nvidia-ml-py`), with a `torch.cuda` fallback for memory; without an NVIDIA GPU it shows "GPU none detected".

**Benchmark / "Will it run?"**
* New **Benchmark** tab (before Advanced). It shows this machine (CPU threads, RAM, GPU name and VRAM) and runs a short test render (512 or 768 px, 6 steps by default, fixed seed) for each selected installed checkpoint, or all installed ones.
* The table lists s/it, total time, load time, peak VRAM, peak RAM, and a rating: 🟢 ≤ 2 s/it, 🟡 ≤ 6 s/it, 🔴 slower on GPU (on CPU: 🟡 ≤ 20 s/it, otherwise 🔴). **Cancel** stops after the current step. Results are saved to `benchmark_results.json` (not committed) so they stay after a restart.
* For models that are not downloaded yet, an **Estimated fit** column gives a static guess from file size and model type compared with your VRAM.

**Variations**
* A collapsible **Variations** panel under the gallery: drop an image, choose *Vary (Subtle)* or *Vary (Strong)*, pick how many (1–8), and press **Make variations**. Tick **New style** to restyle them with a style of your choice. It uses the normal Fooocus Vary path, so the prompt and other settings still apply.

**Face expressions**
* New **Expressions** tab: pick a saved face (or upload one), tick expressions (neutral, happy, laughing, sad, angry, surprised, thinking, crying, winking, scared), optionally add a description, and generate a pack.
* It is prompt-driven and keeps the face with the same FaceSwap (IP-Adapter Face) engine as *Keep this face*, so no extra models are downloaded. The likeness is approximate; expression strength depends on the model.
* Packs are saved to `outputs/expressions/<face>/<expression>.png` with a `manifest.json` (face, model, seed, prompts) for later use by a shorts tool.
* `modules/expressions.py` has a hook (`EXPRESSION_BACKEND` / `apply_expression_backend`) to plug in a LivePortrait-style expression transfer backend later. LivePortrait is not included.

**NSFW-capable presets and streaming blur**
* Two optional presets (not downloaded unless you start with them): `cyberrealistic_pony` ([CyberRealistic Pony V18](https://huggingface.co/cyberdelia/CyberRealisticPony), CreativeML OpenRAIL-M per the HF model card; about 6.9 GB, uses the Pony VAE) and `pony_realism` ([Pony Realism v2.1](https://huggingface.co/LyliaEngine/ponyRealism_v21MainVAE), CDLA-Permissive-2.0; about 7.1 GB). Use them only where legal and follow each model's license.
* **Blur NSFW previews** checkbox (off by default) blurs the preview and gallery images for streaming; click an image to reveal it, click again to blur it. It blurs all previews until clicked, because the built-in SD safety checker model is about 1.2 GB and there is no small, reliable NSFW classifier bundled.

**UI**: same layout, slightly cleaner styling (rounded panels, cleaner fonts, clearer Generate button).

### Install and run on Windows (Revive fork)

1. Install [Python 3.10, 3.11 or 3.12 64-bit](https://www.python.org/downloads/) (tick "Add python.exe to PATH") and [Git](https://git-scm.com/).
2. Clone this fork and switch to the branch:
   ```
   git clone -b revive-phase1 https://github.com/testingthisgithubshit/Fooocus.git
   cd Fooocus
   ```
3. Create a virtual environment and install PyTorch (CUDA 12.8) and the requirements:
   ```
   py -3.12 -m venv venv
   venv\Scripts\activate
   pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
   pip install -r requirements_versions.txt
   ```
4. Start it:
   ```
   python launch.py
   ```
   Use `python launch.py --preset anime` or `--preset realistic` for the other presets. The first start downloads the preset's model (about 7 GB).
   Use `python launch.py` rather than `entry_with_update.py` if you do not want the auto-updater to touch your checkout.

To reuse the official Windows package's embedded Python instead, replace its `Fooocus` folder with this checkout and upgrade torch inside `python_embeded`:
```
.\python_embeded\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.\python_embeded\python.exe -m pip install -r Fooocus\requirements_versions.txt
.\python_embeded\python.exe -s Fooocus\launch.py
```


### AMD Radeon GPUs (ROCm) on Windows

Fooocus runs on AMD Radeon GPUs with AMD's official ROCm builds of PyTorch (built by [TheRock](https://github.com/ROCm/TheRock)). Install the latest [AMD Adrenalin driver](https://www.amd.com/en/support/download/drivers.html) first, and use Python 3.12.

Each AMD GPU family has a `gfx` target. Find yours with `clinfo | findstr gfx`, or use this table (from [Wan2GP's AMD installation guide](https://github.com/deepbeepmeep/Wan2GP/blob/main/docs/AMD-INSTALLATION.md)):

| Family | Target | Example GPUs |
|---|---|---|
| RDNA 4 | gfx1201 | RX 9070 XT, RX 9070, Radeon AI PRO R9700 |
| RDNA 4 | gfx1200 | RX 9060 XT, RX 9060 |
| RDNA 3.5 | gfx1151 | Ryzen AI Max (Strix Halo) |
| RDNA 3.5 | gfx1150 | Radeon 890M / 880M |
| RDNA 3.5 | gfx1152 | Ryzen AI 7 350 |
| RDNA 3.5 | gfx1153 | Radeon 820M |
| RDNA 3 | gfx1100 | RX 7900 XTX, RX 7900 XT, RX 7900 GRE |
| RDNA 3 | gfx1101 | RX 7800 XT, RX 7700 XT |
| RDNA 3 | gfx1102 | RX 7600 XT, RX 7600 |
| RDNA 3 | gfx1103 | Radeon 780M / 760M |
| RDNA 2 | gfx1030 | RX 6950 XT, RX 6900 XT, RX 6800 XT, RX 6800 |
| RDNA 2 | gfx1031 | RX 6750 XT, RX 6700 XT |
| RDNA 2 | gfx1032 | RX 6650 XT, RX 6600 XT, RX 6600 |
| RDNA 2 | gfx1034 | RX 6500 XT |
| RDNA 2 | gfx1035 | Radeon 680M |

In the Fooocus folder, with the virtual environment active, install ROCm PyTorch instead of the NVIDIA build from step 3 above. Replace `gfx1200` with your target:
```
pip install "torch[device-gfx1200]==2.13.0+rocm10.0.0" "torchvision[device-gfx1200]==0.28.0+rocm10.0.0" --index-url https://stable.repo.amd.com/rocm/whl-next/
pip install -r requirements_versions.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Use `--index-url` exactly as shown: with `--extra-index-url`, pip can pick the CPU-only PyTorch from PyPI instead. The check should print a version ending in `+rocm...`, `True` and your card's name ("cuda" in this check is just PyTorch's device name and also applies to AMD). Then start with `python launch.py`.

**AMD defaults added by Revive** (NVIDIA behaviour is unchanged):

* **bf16 VAE on RDNA 3 / RDNA 4.** The VAE (which turns the result into an image) ran in fp32 on AMD, which uses a lot of memory and time. On RDNA 3 and RDNA 4 cards that support bf16 it now runs in bf16, like on recent NVIDIA cards. Older AMD cards (RDNA 2) keep fp32. If a bf16/fp16 decode produces NaN/Inf values, the VAE switches to fp32 and decodes again, and stays in fp32. `--vae-in-fp32`, `--vae-in-bf16` and `--vae-in-fp16` still override this, and the fp32 retry is skipped when you force a VAE dtype. The startup log shows `[ROCm] VAE dtype: ...`.
* **Tiled VAE decode before running out of memory.** If the estimated memory for a full VAE decode is more than the free VRAM, the decode is done in tiles straight away instead of failing first and retrying. The retry on out-of-memory is kept.
* **No always-offload on cards with 12 GB or more.** Upstream Fooocus moves models out of VRAM after every use ("Always offload VRAM"), which costs time on large cards. When the GPU has 12 GB or more of VRAM, this is now turned off automatically. `--always-offload-from-vram` forces the old behaviour, and `--disable-offload-from-vram` still forces it off on any card. Smaller cards keep the upstream default. The startup log shows `[Memory] Always offload from VRAM: on/off (...)`.
* **Faster attention.** ROCm PyTorch keeps its faster AOTriton attention kernels (memory-efficient / flash) off on some AMD cards unless `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` is set. On a ROCm build of PyTorch, Fooocus now sets it before PyTorch loads, unless you already set it yourself. `--no-rocm-experimental-attention` opts out. The warning "Mem Efficient attention on Current AMD GPU is still experimental" is hidden.
* **Shorter first-run warm-up.** On a ROCm build, `MIOPEN_FIND_MODE=FAST` is set if you have not set it, so MIOpen (AMD's convolution library) picks kernels by heuristic instead of benchmarking them the first time a new size is used. `cudnn.benchmark` stays off.

**Benchmark changes:** a **Warm-up first** checkbox (on by default) runs 1 step at 512 px before the timed render, and its time is shown in **Warm-up s** but not counted. **s/it** covers sampling only, **VAE decode s** shows the decode separately, and **Peak VRAM reserved GB** shows `max_memory_reserved` next to **Peak VRAM GB** (`max_memory_allocated`). Peak memory is reset for each model, after the warm-up.

[>>> Click Here to Install Fooocus <<<](#download)

Fooocus is an image generating software (based on [Gradio](https://www.gradio.app/) <a href='https://github.com/gradio-app/gradio'><img src='https://img.shields.io/github/stars/gradio-app/gradio'></a>).

Fooocus presents a rethinking of image generator designs. The software is offline, open source, and free, while at the same time, similar to many online image generators like Midjourney, the manual tweaking is not needed, and users only need to focus on the prompts and images. Fooocus has also simplified the installation: between pressing "download" and generating the first image, the number of needed mouse clicks is strictly limited to less than 3. Minimal GPU memory requirement is 4GB (Nvidia).

**Recently many fake websites exist on Google when you search “fooocus”. Do not trust those – here is the only official source of Fooocus.**

# Project Status: Limited Long-Term Support (LTS) with Bug Fixes Only

The Fooocus project, built entirely on the **Stable Diffusion XL** architecture, is now in a state of limited long-term support (LTS) with bug fixes only. As the existing functionalities are considered as nearly free of programmartic issues (Thanks to [mashb1t](https://github.com/mashb1t)'s huge efforts), future updates will focus exclusively on addressing any bugs that may arise. 

**There are no current plans to migrate to or incorporate newer model architectures.** However, this may change during time with the development of open-source community. For example, if the community converge to one single dominant method for image generation (which may really happen in half or one years given the current status), Fooocus may also migrate to that exact method.

For those interested in utilizing newer models such as **Flux**, we recommend exploring alternative platforms such as [WebUI Forge](https://github.com/lllyasviel/stable-diffusion-webui-forge) (also from us), [ComfyUI/SwarmUI](https://github.com/comfyanonymous/ComfyUI). Additionally, several [excellent forks of Fooocus](https://github.com/lllyasviel/Fooocus?tab=readme-ov-file#forks) are available for experimentation.

Again, recently many fake websites exist on Google when you search “fooocus”. Do **NOT** get Fooocus from those websites – this page is the only official source of Fooocus. We never have any website like such as “fooocus.com”, “fooocus.net”, “fooocus.co”, “fooocus.ai”, “fooocus.org”, “fooocus.pro”, “fooocus.one”. Those websites are ALL FAKE. **They have ABSOLUTLY no relationship to us. Fooocus is a 100% non-commercial offline open-source software.**

# Features

Below is a quick list using Midjourney's examples:

| Midjourney | Fooocus |
| - | - |
| High-quality text-to-image without needing much prompt engineering or parameter tuning. <br> (Unknown method) | High-quality text-to-image without needing much prompt engineering or parameter tuning. <br> (Fooocus has an offline GPT-2 based prompt processing engine and lots of sampling improvements so that results are always beautiful, no matter if your prompt is as short as “house in garden” or as long as 1000 words) |
| V1 V2 V3 V4 | Input Image -> Upscale or Variation -> Vary (Subtle) / Vary (Strong)|
| U1 U2 U3 U4 | Input Image -> Upscale or Variation -> Upscale (1.5x) / Upscale (2x) |
| Inpaint / Up / Down / Left / Right (Pan) | Input Image -> Inpaint or Outpaint -> Inpaint / Up / Down / Left / Right <br> (Fooocus uses its own inpaint algorithm and inpaint models so that results are more satisfying than all other software that uses standard SDXL inpaint method/model) |
| Image Prompt | Input Image -> Image Prompt <br> (Fooocus uses its own image prompt algorithm so that result quality and prompt understanding are more satisfying than all other software that uses standard SDXL methods like standard IP-Adapters or Revisions) |
| --style | Advanced -> Style |
| --stylize | Advanced -> Advanced -> Guidance |
| --niji | [Multiple launchers: "run.bat", "run_anime.bat", and "run_realistic.bat".](https://github.com/lllyasviel/Fooocus/discussions/679) <br> Fooocus support SDXL models on Civitai <br> (You can google search “Civitai” if you do not know about it) |
| --quality | Advanced -> Quality |
| --repeat | Advanced -> Image Number |
| Multi Prompts (::) | Just use multiple lines of prompts |
| Prompt Weights | You can use " I am (happy:1.5)". <br> Fooocus uses A1111's reweighting algorithm so that results are better than ComfyUI if users directly copy prompts from Civitai. (Because if prompts are written in ComfyUI's reweighting, users are less likely to copy prompt texts as they prefer dragging files) <br> To use embedding, you can use "(embedding:file_name:1.1)" |
| --no | Advanced -> Negative Prompt |
| --ar | Advanced -> Aspect Ratios |
| InsightFace | Input Image -> Image Prompt -> Advanced -> FaceSwap |
| Describe | Input Image -> Describe |

Below is a quick list using LeonardoAI's examples:

| LeonardoAI | Fooocus |
| - | - |
| Prompt Magic | Advanced -> Style -> Fooocus V2 |
| Advanced Sampler Parameters (like Contrast/Sharpness/etc) | Advanced -> Advanced -> Sampling Sharpness / etc |
| User-friendly ControlNets | Input Image -> Image Prompt -> Advanced |

Also, [click here to browse the advanced features.](https://github.com/lllyasviel/Fooocus/discussions/117)

# Download

### Windows

You can directly download Fooocus with:

**[>>> Click here to download <<<](https://github.com/lllyasviel/Fooocus/releases/download/v2.5.0/Fooocus_win64_2-5-0.7z)**

After you download the file, please uncompress it and then run the "run.bat".

![image](https://github.com/lllyasviel/Fooocus/assets/19834515/c49269c4-c274-4893-b368-047c401cc58c)

The first time you launch the software, it will automatically download models:

1. It will download [default models](#models) to the folder "Fooocus\models\checkpoints" given different presets. You can download them in advance if you do not want automatic download.
2. Note that if you use inpaint, at the first time you inpaint an image, it will download [Fooocus's own inpaint control model from here](https://huggingface.co/lllyasviel/fooocus_inpaint/resolve/main/inpaint_v26.fooocus.patch) as the file "Fooocus\models\inpaint\inpaint_v26.fooocus.patch" (the size of this file is 1.28GB).

After Fooocus 2.1.60, you will also have `run_anime.bat` and `run_realistic.bat`. They are different model presets (and require different models, but they will be automatically downloaded). [Check here for more details](https://github.com/lllyasviel/Fooocus/discussions/679).

After Fooocus 2.3.0 you can also switch presets directly in the browser. Keep in mind to add these arguments if you want to change the default behavior:
* Use `--disable-preset-selection` to disable preset selection in the browser.
* Use `--always-download-new-model` to download missing models on preset switch. Default is fallback to `previous_default_models` defined in the corresponding preset, also see terminal output.

![image](https://github.com/lllyasviel/Fooocus/assets/19834515/d386f817-4bd7-490c-ad89-c1e228c23447)

If you already have these files, you can copy them to the above locations to speed up installation.

Note that if you see **"MetadataIncompleteBuffer" or "PytorchStreamReader"**, then your model files are corrupted. Please download models again.

Below is a test on a relatively low-end laptop with **16GB System RAM** and **6GB VRAM** (Nvidia 3060 laptop). The speed on this machine is about 1.35 seconds per iteration. Pretty impressive – nowadays laptops with 3060 are usually at very acceptable price.

![image](https://github.com/lllyasviel/Fooocus/assets/19834515/938737a5-b105-4f19-b051-81356cb7c495)

Besides, recently many other software report that Nvidia driver above 532 is sometimes 10x slower than Nvidia driver 531. If your generation time is very long, consider download [Nvidia Driver 531 Laptop](https://www.nvidia.com/download/driverResults.aspx/199991/en-us/) or [Nvidia Driver 531 Desktop](https://www.nvidia.com/download/driverResults.aspx/199990/en-us/).

Note that the minimal requirement is **4GB Nvidia GPU memory (4GB VRAM)** and **8GB system memory (8GB RAM)**. This requires using Microsoft’s Virtual Swap technique, which is automatically enabled by your Windows installation in most cases, so you often do not need to do anything about it. However, if you are not sure, or if you manually turned it off (would anyone really do that?), or **if you see any "RuntimeError: CPUAllocator"**, you can enable it here:

<details>
<summary>Click here to see the image instructions. </summary>

![image](https://github.com/lllyasviel/Fooocus/assets/19834515/2a06b130-fe9b-4504-94f1-2763be4476e9)

**And make sure that you have at least 40GB free space on each drive if you still see "RuntimeError: CPUAllocator" !**

</details>

Please open an issue if you use similar devices but still cannot achieve acceptable performances.

Note that the [minimal requirement](#minimal-requirement) for different platforms is different.

See also the common problems and troubleshoots [here](troubleshoot.md).

### Colab

(Last tested - 2024 Aug 12 by [mashb1t](https://github.com/mashb1t))

| Colab | Info
| --- | --- |
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lllyasviel/Fooocus/blob/main/fooocus_colab.ipynb) | Fooocus Official

In Colab, you can modify the last line to `!python entry_with_update.py --share --always-high-vram` or `!python entry_with_update.py --share --always-high-vram --preset anime` or `!python entry_with_update.py --share --always-high-vram --preset realistic` for Fooocus Default/Anime/Realistic Edition.

You can also change the preset in the UI. Please be aware that this may lead to timeouts after 60 seconds. If this is the case, please wait until the download has finished, change the preset to initial and back to the one you've selected or reload the page.

Note that this Colab will disable refiner by default because Colab free's resources are relatively limited (and some "big" features like image prompt may cause free-tier Colab to disconnect). We make sure that basic text-to-image is always working on free-tier Colab.

Using `--always-high-vram` shifts resource allocation from RAM to VRAM and achieves the overall best balance between performance, flexibility and stability on the default T4 instance. Please find more information [here](https://github.com/lllyasviel/Fooocus/pull/1710#issuecomment-1989185346).

Thanks to [camenduru](https://github.com/camenduru) for the template!

### Linux (Using Anaconda)

If you want to use Anaconda/Miniconda, you can

    git clone https://github.com/lllyasviel/Fooocus.git
    cd Fooocus
    conda env create -f environment.yaml
    conda activate fooocus
    pip install -r requirements_versions.txt

Then download the models: download [default models](#models) to the folder "Fooocus\models\checkpoints". **Or let Fooocus automatically download the models** using the launcher:

    conda activate fooocus
    python entry_with_update.py

Or, if you want to open a remote port, use

    conda activate fooocus
    python entry_with_update.py --listen

Use `python entry_with_update.py --preset anime` or `python entry_with_update.py --preset realistic` for Fooocus Anime/Realistic Edition.

### Linux (Using Python Venv)

Your Linux needs to have **Python 3.10** installed, and let's say your Python can be called with the command **python3** with your venv system working; you can

    git clone https://github.com/lllyasviel/Fooocus.git
    cd Fooocus
    python3 -m venv fooocus_env
    source fooocus_env/bin/activate
    pip install -r requirements_versions.txt

See the above sections for model downloads. You can launch the software with:

    source fooocus_env/bin/activate
    python entry_with_update.py

Or, if you want to open a remote port, use

    source fooocus_env/bin/activate
    python entry_with_update.py --listen

Use `python entry_with_update.py --preset anime` or `python entry_with_update.py --preset realistic` for Fooocus Anime/Realistic Edition.

### Linux (Using native system Python)

If you know what you are doing, and your Linux already has **Python 3.10** installed, and your Python can be called with the command **python3** (and Pip with **pip3**), you can

    git clone https://github.com/lllyasviel/Fooocus.git
    cd Fooocus
    pip3 install -r requirements_versions.txt

See the above sections for model downloads. You can launch the software with:

    python3 entry_with_update.py

Or, if you want to open a remote port, use

    python3 entry_with_update.py --listen

Use `python entry_with_update.py --preset anime` or `python entry_with_update.py --preset realistic` for Fooocus Anime/Realistic Edition.

### Linux (AMD GPUs)

Note that the [minimal requirement](#minimal-requirement) for different platforms is different.

Same with the above instructions. You need to change torch to the AMD version

    pip uninstall torch torchvision torchaudio torchtext functorch xformers 
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm5.6

AMD is not intensively tested, however. The AMD support is in beta.

Use `python entry_with_update.py --preset anime` or `python entry_with_update.py --preset realistic` for Fooocus Anime/Realistic Edition.

### Windows (AMD GPUs)

Note that the [minimal requirement](#minimal-requirement) for different platforms is different.

Same with Windows. Download the software and edit the content of `run.bat` as:

    .\python_embeded\python.exe -m pip uninstall torch torchvision torchaudio torchtext functorch xformers -y
    .\python_embeded\python.exe -m pip install torch-directml
    .\python_embeded\python.exe -s Fooocus\entry_with_update.py --directml
    pause

Then run the `run.bat`.

AMD is not intensively tested, however. The AMD support is in beta.

For AMD, use `.\python_embeded\python.exe Fooocus\entry_with_update.py --directml --preset anime` or `.\python_embeded\python.exe Fooocus\entry_with_update.py --directml --preset realistic` for Fooocus Anime/Realistic Edition.

### Mac

Note that the [minimal requirement](#minimal-requirement) for different platforms is different.

Mac is not intensively tested. Below is an unofficial guideline for using Mac. You can discuss problems [here](https://github.com/lllyasviel/Fooocus/pull/129).

You can install Fooocus on Apple Mac silicon (M1 or M2) with macOS 'Catalina' or a newer version. Fooocus runs on Apple silicon computers via [PyTorch](https://pytorch.org/get-started/locally/) MPS device acceleration. Mac Silicon computers don't come with a dedicated graphics card, resulting in significantly longer image processing times compared to computers with dedicated graphics cards.

1. Install the conda package manager and pytorch nightly. Read the [Accelerated PyTorch training on Mac](https://developer.apple.com/metal/pytorch/) Apple Developer guide for instructions. Make sure pytorch recognizes your MPS device.
1. Open the macOS Terminal app and clone this repository with `git clone https://github.com/lllyasviel/Fooocus.git`.
1. Change to the new Fooocus directory, `cd Fooocus`.
1. Create a new conda environment, `conda env create -f environment.yaml`.
1. Activate your new conda environment, `conda activate fooocus`.
1. Install the packages required by Fooocus, `pip install -r requirements_versions.txt`.
1. Launch Fooocus by running `python entry_with_update.py`. (Some Mac M2 users may need `python entry_with_update.py --disable-offload-from-vram` to speed up model loading/unloading.) The first time you run Fooocus, it will automatically download the Stable Diffusion SDXL models and will take a significant amount of time, depending on your internet connection.

Use `python entry_with_update.py --preset anime` or `python entry_with_update.py --preset realistic` for Fooocus Anime/Realistic Edition.

### Docker

See [docker.md](docker.md)

### Download Previous Version

See the guidelines [here](https://github.com/lllyasviel/Fooocus/discussions/1405).

## Minimal Requirement

Below is the minimal requirement for running Fooocus locally. If your device capability is lower than this spec, you may not be able to use Fooocus locally. (Please let us know, in any case, if your device capability is lower but Fooocus still works.)

| Operating System  | GPU                          | Minimal GPU Memory           | Minimal System Memory     | [System Swap](troubleshoot.md) | Note                                                                       |
|-------------------|------------------------------|------------------------------|---------------------------|--------------------------------|----------------------------------------------------------------------------|
| Windows/Linux     | Nvidia RTX 4XXX              | 4GB                          | 8GB                       | Required                       | fastest                                                                    |
| Windows/Linux     | Nvidia RTX 3XXX              | 4GB                          | 8GB                       | Required                       | usually faster than RTX 2XXX                                               |
| Windows/Linux     | Nvidia RTX 2XXX              | 4GB                          | 8GB                       | Required                       | usually faster than GTX 1XXX                                               |
| Windows/Linux     | Nvidia GTX 1XXX              | 8GB (&ast; 6GB uncertain)    | 8GB                       | Required                       | only marginally faster than CPU                                            |
| Windows/Linux     | Nvidia GTX 9XX               | 8GB                          | 8GB                       | Required                       | faster or slower than CPU                                                  |
| Windows/Linux     | Nvidia GTX < 9XX             | Not supported                | /                         | /                              | /                                                                          |
| Windows           | AMD GPU                      | 8GB    (updated 2023 Dec 30) | 8GB                       | Required                       | via DirectML (&ast; ROCm is on hold), about 3x slower than Nvidia RTX 3XXX |
| Linux             | AMD GPU                      | 8GB                          | 8GB                       | Required                       | via ROCm, about 1.5x slower than Nvidia RTX 3XXX                           |
| Mac               | M1/M2 MPS                    | Shared                       | Shared                    | Shared                         | about 9x slower than Nvidia RTX 3XXX                                       |
| Windows/Linux/Mac | only use CPU                 | 0GB                          | 32GB                      | Required                       | about 17x slower than Nvidia RTX 3XXX                                      |

&ast; AMD GPU ROCm (on hold): The AMD is still working on supporting ROCm on Windows.

&ast; Nvidia GTX 1XXX 6GB uncertain: Some people report 6GB success on GTX 10XX, but some other people report failure cases.

*Note that Fooocus is only for extremely high quality image generating. We will not support smaller models to reduce the requirement and sacrifice result quality.*

## Troubleshoot

See the common problems [here](troubleshoot.md).

## Default Models
<a name="models"></a>

Given different goals, the default models and configs of Fooocus are different:

| Task      | Windows | Linux args | Main Model                  | Refiner | Config                                                                         |
|-----------| --- | --- |-----------------------------| --- |--------------------------------------------------------------------------------|
| General   | run.bat |  | juggernautXL_v8Rundiffusion | not used | [here](https://github.com/lllyasviel/Fooocus/blob/main/presets/default.json)   |
| Realistic | run_realistic.bat | --preset realistic | realisticStockPhoto_v20     | not used | [here](https://github.com/lllyasviel/Fooocus/blob/main/presets/realistic.json) |
| Anime     | run_anime.bat | --preset anime | animaPencilXL_v500          | not used | [here](https://github.com/lllyasviel/Fooocus/blob/main/presets/anime.json)     |

Note that the download is **automatic** - you do not need to do anything if the internet connection is okay. However, you can download them manually if you (or move them from somewhere else) have your own preparation.

## UI Access and Authentication
In addition to running on localhost, Fooocus can also expose its UI in two ways: 
* Local UI listener: use `--listen` (specify port e.g. with `--port 8888`). 
* API access: use `--share` (registers an endpoint at `.gradio.live`).

In both ways the access is unauthenticated by default. You can add basic authentication by creating a file called `auth.json` in the main directory, which contains a list of JSON objects with the keys `user` and `pass` (see example in [auth-example.json](./auth-example.json)).

## List of "Hidden" Tricks
<a name="tech_list"></a>

<details>
<summary>Click to see a list of tricks. Those are based on SDXL and are not very up-to-date with latest models.</summary>

1. GPT2-based [prompt expansion as a dynamic style "Fooocus V2".](https://github.com/lllyasviel/Fooocus/discussions/117#raw) (similar to Midjourney's hidden pre-processing and "raw" mode, or the LeonardoAI's Prompt Magic).
2. Native refiner swap inside one single k-sampler. The advantage is that the refiner model can now reuse the base model's momentum (or ODE's history parameters) collected from k-sampling to achieve more coherent sampling. In Automatic1111's high-res fix and ComfyUI's node system, the base model and refiner use two independent k-samplers, which means the momentum is largely wasted, and the sampling continuity is broken. Fooocus uses its own advanced k-diffusion sampling that ensures seamless, native, and continuous swap in a refiner setup. (Update Aug 13: Actually, I discussed this with Automatic1111 several days ago, and it seems that the “native refiner swap inside one single k-sampler” is [merged]( https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12371) into the dev branch of webui. Great!)
3. Negative ADM guidance. Because the highest resolution level of XL Base does not have cross attentions, the positive and negative signals for XL's highest resolution level cannot receive enough contrasts during the CFG sampling, causing the results to look a bit plastic or overly smooth in certain cases. Fortunately, since the XL's highest resolution level is still conditioned on image aspect ratios (ADM), we can modify the adm on the positive/negative side to compensate for the lack of CFG contrast in the highest resolution level. (Update Aug 16, the IOS App [Draw Things](https://apps.apple.com/us/app/draw-things-ai-generation/id6444050820) will support Negative ADM Guidance. Great!)
4. We implemented a carefully tuned variation of Section 5.1 of ["Improving Sample Quality of Diffusion Models Using Self-Attention Guidance"](https://arxiv.org/pdf/2210.00939.pdf). The weight is set to very low, but this is Fooocus's final guarantee to make sure that the XL will never yield an overly smooth or plastic appearance (examples [here](https://github.com/lllyasviel/Fooocus/discussions/117#sharpness)). This can almost eliminate all cases for which XL still occasionally produces overly smooth results, even with negative ADM guidance. (Update 2023 Aug 18, the Gaussian kernel of SAG is changed to an anisotropic kernel for better structure preservation and fewer artifacts.)
5. We modified the style templates a bit and added the "cinematic-default".
6. We tested the "sd_xl_offset_example-lora_1.0.safetensors" and it seems that when the lora weight is below 0.5, the results are always better than XL without lora.
7. The parameters of samplers are carefully tuned.
8. Because XL uses positional encoding for generation resolution, images generated by several fixed resolutions look a bit better than those from arbitrary resolutions (because the positional encoding is not very good at handling int numbers that are unseen during training). This suggests that the resolutions in UI may be hard coded for best results.
9. Separated prompts for two different text encoders seem unnecessary. Separated prompts for the base model and refiner may work, but the effects are random, and we refrain from implementing this.
10. The DPM family seems well-suited for XL since XL sometimes generates overly smooth texture, but the DPM family sometimes generates overly dense detail in texture. Their joint effect looks neutral and appealing to human perception.
11. A carefully designed system for balancing multiple styles as well as prompt expansion.
12. Using automatic1111's method to normalize prompt emphasizing. This significantly improves results when users directly copy prompts from civitai.
13. The joint swap system of the refiner now also supports img2img and upscale in a seamless way.
14. CFG Scale and TSNR correction (tuned for SDXL) when CFG is bigger than 10.
</details>

## Customization

After the first time you run Fooocus, a config file will be generated at `Fooocus\config.txt`. This file can be edited to change the model path or default parameters.

For example, an edited `Fooocus\config.txt` (this file will be generated after the first launch) may look like this:

```json
{
    "path_checkpoints": "D:\\Fooocus\\models\\checkpoints",
    "path_loras": "D:\\Fooocus\\models\\loras",
    "path_embeddings": "D:\\Fooocus\\models\\embeddings",
    "path_vae_approx": "D:\\Fooocus\\models\\vae_approx",
    "path_upscale_models": "D:\\Fooocus\\models\\upscale_models",
    "path_inpaint": "D:\\Fooocus\\models\\inpaint",
    "path_controlnet": "D:\\Fooocus\\models\\controlnet",
    "path_clip_vision": "D:\\Fooocus\\models\\clip_vision",
    "path_fooocus_expansion": "D:\\Fooocus\\models\\prompt_expansion\\fooocus_expansion",
    "path_outputs": "D:\\Fooocus\\outputs",
    "default_model": "realisticStockPhoto_v10.safetensors",
    "default_refiner": "",
    "default_loras": [["lora_filename_1.safetensors", 0.5], ["lora_filename_2.safetensors", 0.5]],
    "default_cfg_scale": 3.0,
    "default_sampler": "dpmpp_2m",
    "default_scheduler": "karras",
    "default_negative_prompt": "low quality",
    "default_positive_prompt": "",
    "default_styles": [
        "Fooocus V2",
        "Fooocus Photograph",
        "Fooocus Negative"
    ]
}
```

Many other keys, formats, and examples are in `Fooocus\config_modification_tutorial.txt` (this file will be generated after the first launch).

Consider twice before you really change the config. If you find yourself breaking things, just delete `Fooocus\config.txt`. Fooocus will go back to default.

A safer way is just to try "run_anime.bat" or "run_realistic.bat" - they should already be good enough for different tasks.

~Note that `user_path_config.txt` is deprecated and will be removed soon.~ (Edit: it is already removed.)

### All CMD Flags

```
entry_with_update.py  [-h] [--listen [IP]] [--port PORT]
                      [--disable-header-check [ORIGIN]]
                      [--web-upload-size WEB_UPLOAD_SIZE]
                      [--hf-mirror HF_MIRROR]
                      [--external-working-path PATH [PATH ...]]
                      [--output-path OUTPUT_PATH]
                      [--temp-path TEMP_PATH] [--cache-path CACHE_PATH]
                      [--in-browser] [--disable-in-browser]
                      [--gpu-device-id DEVICE_ID]
                      [--async-cuda-allocation | --disable-async-cuda-allocation]
                      [--disable-attention-upcast]
                      [--all-in-fp32 | --all-in-fp16]
                      [--unet-in-bf16 | --unet-in-fp16 | --unet-in-fp8-e4m3fn | --unet-in-fp8-e5m2]
                      [--vae-in-fp16 | --vae-in-fp32 | --vae-in-bf16]
                      [--vae-in-cpu]
                      [--clip-in-fp8-e4m3fn | --clip-in-fp8-e5m2 | --clip-in-fp16 | --clip-in-fp32]
                      [--directml [DIRECTML_DEVICE]]
                      [--disable-ipex-hijack]
                      [--preview-option [none,auto,fast,taesd]]
                      [--attention-split | --attention-quad | --attention-pytorch]
                      [--disable-xformers]
                      [--always-gpu | --always-high-vram | --always-normal-vram | --always-low-vram | --always-no-vram | --always-cpu [CPU_NUM_THREADS]]
                      [--always-offload-from-vram]
                      [--pytorch-deterministic] [--disable-server-log]
                      [--debug-mode] [--is-windows-embedded-python]
                      [--disable-server-info] [--multi-user] [--share]
                      [--preset PRESET] [--disable-preset-selection]
                      [--language LANGUAGE]
                      [--disable-offload-from-vram] [--theme THEME]
                      [--disable-image-log] [--disable-analytics]
                      [--disable-metadata] [--disable-preset-download]
                      [--disable-enhance-output-sorting]
                      [--enable-auto-describe-image]
                      [--always-download-new-model]
                      [--rebuild-hash-cache [CPU_NUM_THREADS]]
```

## Inline Prompt Features

### Wildcards

Example prompt: `__color__ flower`

Processed for positive and negative prompt.

Selects a random wildcard from a predefined list of options, in this case the `wildcards/color.txt` file. 
The wildcard will be replaced with a random color (randomness based on seed). 
You can also disable randomness and process a wildcard file from top to bottom by enabling the checkbox `Read wildcards in order` in Developer Debug Mode.

Wildcards can be nested and combined, and multiple wildcards can be used in the same prompt (example see `wildcards/color_flower.txt`).

### Array Processing

Example prompt: `[[red, green, blue]] flower`

Processed only for positive prompt.

Processes the array from left to right, generating a separate image for each element in the array. In this case 3 images would be generated, one for each color.
Increase the image number to 3 to generate all 3 variants.

Arrays can not be nested, but multiple arrays can be used in the same prompt.
Does support inline LoRAs as array elements!

### Inline LoRAs

Example prompt: `flower <lora:sunflowers:1.2>`

Processed only for positive prompt.

Applies a LoRA to the prompt. The LoRA file must be located in the `models/loras` directory.

## Advanced Features

[Click here to browse the advanced features.](https://github.com/lllyasviel/Fooocus/discussions/117)

## Forks

Below are some Forks to Fooocus:

| Fooocus' forks |
| - |
| [fenneishi/Fooocus-Control](https://github.com/fenneishi/Fooocus-Control) </br>[runew0lf/RuinedFooocus](https://github.com/runew0lf/RuinedFooocus) </br> [MoonRide303/Fooocus-MRE](https://github.com/MoonRide303/Fooocus-MRE) </br> [mashb1t/Fooocus](https://github.com/mashb1t/Fooocus) </br> and so on ... |

## Thanks

Many thanks to [twri](https://github.com/twri) and [3Diva](https://github.com/3Diva) and [Marc K3nt3L](https://github.com/K3nt3L) for creating additional SDXL styles available in Fooocus. 

The project starts from a mixture of [Stable Diffusion WebUI](https://github.com/AUTOMATIC1111/stable-diffusion-webui) and [ComfyUI](https://github.com/comfyanonymous/ComfyUI) codebases.

Also, thanks [daswer123](https://github.com/daswer123) for contributing the Canvas Zoom!

## Update Log

The log is [here](update_log.md).

## Localization/Translation/I18N

You can put json files in the `language` folder to translate the user interface.

For example, below is the content of `Fooocus/language/example.json`:

```json
{
  "Generate": "生成",
  "Input Image": "入力画像",
  "Advanced": "고급",
  "SAI 3D Model": "SAI 3D Modèle"
}
```

If you add `--language example` arg, Fooocus will read `Fooocus/language/example.json` to translate the UI.

For example, you can edit the ending line of Windows `run.bat` as

    .\python_embeded\python.exe -s Fooocus\entry_with_update.py --language example

Or `run_anime.bat` as

    .\python_embeded\python.exe -s Fooocus\entry_with_update.py --language example --preset anime

Or `run_realistic.bat` as

    .\python_embeded\python.exe -s Fooocus\entry_with_update.py --language example --preset realistic

For practical translation, you may create your own file like `Fooocus/language/jp.json` or `Fooocus/language/cn.json` and then use flag `--language jp` or `--language cn`. Apparently, these files do not exist now. **We need your help to create these files!**

Note that if no `--language` is given and at the same time `Fooocus/language/default.json` exists, Fooocus will always load `Fooocus/language/default.json` for translation. By default, the file `Fooocus/language/default.json` does not exist.

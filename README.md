# MiniMax RefMod

[![MiniMax RefMod](assets/ggf-refmod.png)](https://getgoingfast.pro/tools/ggf-refmod/)

A standalone Get Going Fast app for creating reusable MiniMax H3 references and generating video with native audio. Navy/gold GGF interface; app-owned inference worker; no ComfyUI installation, server, node editor, API account, or API key.

[Get Going Fast tool page and Windows quick installer](https://getgoingfast.pro/tools/ggf-refmod/)

## Manual Windows install

Use Windows x64 with an NVIDIA GPU and a driver compatible with CUDA 13.0. Install [Git for Windows](https://git-scm.com/downloads/win) and [64-bit Python 3.11](https://www.python.org/downloads/windows/) with the Python launcher. Open **Command Prompt** in a writable folder with enough space for the app, dependencies and models.

1. Clone this release from GitHub and enter its folder.

   ```bat
   git clone --branch v0.11.5 --depth 1 https://github.com/gjnave/GGF-RefMod.git Minimax-Refmod
   cd Minimax-Refmod
   ```

   A secondary source mirror is on [Codeberg](https://codeberg.org/Cognibuild/MiniMax-RefMod-GGF). The lean Windows installer fetches a checksum-verified release archive.

2. Create the private Python environment and install the CUDA build of PyTorch and the app requirements.

   ```bat
   py -3.11 -m venv .venv
   .venv\Scripts\python.exe -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu130
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   .venv\Scripts\python.exe -m pip check
   ```

3. Check your GPU and the app, then launch it. For later launches, open Command Prompt in this same folder and repeat the last command.

   ```bat
   .venv\Scripts\python.exe app.py --self-check
   .venv\Scripts\python.exe app.py
   ```

4. Open **Settings** to download or link models. Model files are separate from the code. The default local address is `http://127.0.0.1:7900`. The application can choose another port if it is occupied. An optional [aria2c Windows x64 release](https://github.com/aria2/aria2/releases/tag/release-1.37.0) enables parallel downloads. Extract its folder inside `runtime/tools/` so the executable is at `runtime/tools/aria2-1.37.0-win-64bit-build1/aria2c.exe`. A manual install without aria2c uses Windows curl.

## Updating

Use **Settings → Check for updates → Update app**, or close RefMod and run **UPDATE.bat** from the member package. The app checks the published release, verifies the source archive, validates the updated code and saves replaced files under `runtime/update-backups/`. Models, references, outputs, queue history and settings stay in place. The Settings action restarts the app after installation. An interrupted generation can restart on the next launch.

For a manual source installation, close the app and run:

```bat
.venv\Scripts\python.exe app_updates.py --update
```

If an update changes Python dependencies, the updater builds a separate environment under `runtime/environments/`. The launcher selects it automatically. Update diagnostics are in `runtime/updates/` and Settings displays the last result.

## Models

### Pika H3 Flex (default in 0.11.5)

The default generation preset is **Pika Flex · automatic**. It selects the Pika multimodal RefMod task when references are selected, or Pika text / first-last otherwise. Pika uses its matching native INT8 model rather than GrizzlyMax INT4. On the first launch of this update, old generation defaults migrate to Pika; the previous controls are retained in the private workspace state. Later explicit preset choices and project reuse remain available.

In **Settings → Models to manage**, choose **Pika default models (text + RefMods)**, then **Download missing models**. The complete automatic-mode set is approximately **67.35 GB** on a fresh installation. The smaller **Pika text / first-last models** and **Pika multimodal RefMod models** sets are also available. Existing verified encoders and VAEs are reused. Each complete Pika set is approximately 44.43 GB on a fresh install. On an existing standard INT8 installation, text/first-last adds a 1.96 GB adapter; the reference task adds its own 20.97 GB Ref2VA checkpoint and 1.96 GB adapter. All three optional downloads have pinned revisions and SHA-256 hashes. They are excluded from the older complete/Turbo download set.

You can also choose either Pika task explicitly in Generate. Both modes use the matching native INT8 checkpoint, their own adapter at strength 1.0, CFG 1, LCM and the trained six-step sigma schedule. The Settings model default is preserved. For the reference task, you can explicitly select the linked GrizzlyMax Ref2VA INT4 hybrid. The text / first-last task requires its FL2VA checkpoint, so that particular combination with the Ref2VA hybrid is rejected before submission. Turbo and Fast Preview remain available with their original settings.

Text / first-last supports a prompt and optional endpoint images. **Pika RefMods** accepts saved image, video, audio and mixed bundles through the existing native reference-latent pipeline. Audio-only RefMods also work. Every active member of a selected bundle is used, whether or not its name appears in the prompt. Each active reference contributes to memory use. Compatible MiniMax H3 LoRAs, endpoint frames and upscale/refine remain available. Switching presets preserves these selections. Endpoint guides are rebuilt at the larger canvas for refinement and the ending guide follows the exported clip length. RefMod compatibility is checked before a submission enters the queue, and the worker validates it again.

Version 0.12.0 was exercised with real RTX 4090 renders: combined image/video/audio references, an existing mixed image/30-second-audio bundle, audio-only references, native INT8 and linked GrizzlyMax INT4. Another render combined references, endpoint frames, a nonzero matching test LoRA and upscale/refinement. Each exported three-second MP4 contained 72 video frames and native audio; sampler checks verified the selected reference types and endpoint indices. These checks establish pipeline operation, not a guarantee of any particular voice likeness or LoRA style.

Release smoke test on the RTX 4090, using the same saved image RefMod, prompt, seed and 124-frame 1024×576 output: Pika generation took 88.84 seconds versus 99.45 seconds for GrizzlyMax INT4 Turbo. Including separate worker startup and exit, the measured runs were 93.53 and 101.80 seconds (about 8% less elapsed time). This is one matched smoke comparison, not a general hardware benchmark.

Pika’s published duration range is 5–15 seconds. This app accepts positive durations, snapped upward to the model’s `17k+5` frame grid at 24 fps. New exports match the entered duration at 24 fps: one second is 24 frames, three seconds is 72 frames. Inference still generates the padded model frame count internally; the app trims video and audio together before saving. Older queued jobs without the explicit export length retain their original behavior. Changing presets or references preserves the duration you entered. Longer clips require more memory and rendering time. Start at 0.6 MP / 5 seconds. The initial real-GPU tests on an RTX 4090 produced 124-frame 1024×576 MP4s with native 32 kHz audio in both modes. Text mode took 100.95 seconds with 20,642 MiB peak PyTorch reserved memory; one saved-image RefMod took 81.61 seconds with 20,664 MiB. These are measurements of this configuration, not whole-device VRAM minima or a benchmark against Turbo. 12/16 GB support has not been validated here. VSA and Semantic Bridge are not part of these presets.

The 0.12.0 release includes Pika, favorites, thumbnail pagination, shot lineups, MP4 stitching and app updates. The member ZIP contains only the Windows entry points and notices; INSTALL.bat fetches pinned source and models remain managed inside the app.

References: [Pika Labs model card](https://huggingface.co/Pika-Labs/Pika-H3-Flex), [native Comfy tutorial](https://docs.comfy.org/tutorials/video/pika/pika-h3-flex), and [the supplied community workflow](https://huggingface.co/Thelocallab/Pika-H3-Flex-ComfyUI-Workflow).

To use GrizzlyMax INT4, choose **Settings → Link and Use GrizzlyMax Models** and select its models folder. You can also paste the checkpoint path in the GrizzlyMax field and press Enter. A verified hybrid becomes the active video model. This selection applies to future jobs using the Settings default.

The RefMod creator set is approximately **5.81 GB**: video and audio VAEs. Creating only visual RefMods needs the video VAE; audio-only references need the audio VAE.

The complete set is approximately **47.56 GB**, including those VAEs, the FL2VA INT8 video model, Qwen3-VL-32B NVFP4 text encoder, Turbo adapter, learned latent upscaler, matching FL2VA DMD adapter, and refinement adapter. Additional disk is needed for dependencies, inputs, jobs, and outputs. Weights are not included in the ZIP.

The installer sets up aria2c 1.37.0 in the app runtime. Model downloads start in Settings. RefMod downloads one model at a time using up to four connections and shows the current file, downloaded bytes, speed, and estimated time remaining. **Reconnect and resume** opens fresh connections for the current file. **Stop model operation** saves progress for the next **Download missing models** run. Leave the partial file and its aria2 control file together.

Existing sequential curl partials can resume in aria2c. Older installs can use curl for sequential transfers until the updated installer is run. Each file is checked against its pinned size and SHA-256 in `models.lock.json` before being marked installed. Hash failures preserve the received file under an `.unverified-*` name.

For standard MiniMax models, choose **Settings → Browse and Use MiniMax Models** and select a folder. You can also paste a folder or a single checkpoint in the MiniMax field and press Enter. RefMod scans subfolders and links verified files in place. Linking a standard video checkpoint switches the active model to MiniMax H3 INT8. Linking only supporting files keeps the current video model.

The MiniMax H3 INT8 video model accepts the official FL2VA pruned (20.97 GB) and full (34.04 GB) ConvRot checkpoints. For example, selecting `M:\models` will find `M:\models\diffusion_models\Model_minimax\minimax_h3_fl2va_int8_convrot.safetensors`. The full checkpoint is an optional link; the standard model download uses the pruned checkpoint. Use the separate GrizzlyMax picker only for its INT4 hybrid.


## Create RefMod

Upload images/videos and optionally an audio clip. Full Reference retains encoded detail. Compressed Reference pools the latent representation and can refine that representation; it does not train the MiniMax diffusion model or create a LoRA. Exact facial identity can deteriorate with compression.

Choose a name and purpose such as identity, clothing, style, motion, or background. Advanced controls expose reference resolution, input-frame sampling, token budgets, pooling, video temporal limits, audio duration/type, and separate-file versus bundle saving. Images are normalized using their displayed EXIF orientation. Videos are sampled over the clip rather than simply taking the opening frames. Full Reference defaults to a 56-source-frame temporal limit; the older limit of 16 could reduce video references to a still. Use 22 or more to retain multiple temporal frames, subject to the source length and token budget. Compressed Reference interprets this field as its latent-frame limit. Embedded video audio is not implicitly extracted; provide an audio reference separately.

Each uploaded reference appears directly below its input. Images display inline; videos and audio have playback controls. For clips that need conversion for browser playback, the app shows a labeled preview of up to 15 seconds. Creation always uses the original file. The optional first and last frame inputs also show their selected images.

Saved files live under `models/refmods/`. Names include a unique job suffix to preserve earlier results. When importing a saved RefMod, the app shows its metadata before you add it to the library.

## Generate Video

Under **Generation preset**, **Pika Flex · automatic** is the default. Pika keeps video/audio RefMods, compatible LoRAs and upscale available. You can also choose **Turbo (8 steps)**, **Fast Preview (4 steps)** for a quicker draft, or **Custom steps** to choose a step count without a built-in speed adapter. Fast Preview uses the LightX2V FL2V v1.2 adapter with Euler, a simple schedule and video/audio shifts of 6/3. To install just this optional adapter, go to **Settings → Fast Preview adapter only (1.96 GB) → Download missing models**, or use **Browse and Use MiniMax Models** with the folder containing the file. It is separate from the standard 47.56 GB model set. Existing installations can reuse their video model, including the linked GrizzlyMax INT4 hybrid.

**Turbo Draft** combines the two-step pi-H3 direct video decoder with Plato's Qwen 3.5 2B prompt encoder. In **Settings → Model sets**, choose **Turbo Draft · optional** to see the remaining download size and install the set. It adds about 7 GB when the shared pruned H3 INT8 checkpoint and audio/video VAEs are already available. Choose **Turbo Draft · pi-H3 + Plato (2 steps)** under **Generation preset**. Text-only generation, saved RefMods, RefPacks, opening/ending frames, compatible H3 LoRAs and upscale share the regular input pipeline. Reference fidelity and motion quality can differ with two-step sampling. Both modes can run in the same install.

### Render First Frame

To reuse a moment from a generated video, pause it in **Generate Video** and click **Capture Frame**. RefMod saves the frame as a PNG, loads it into **Optional first frame**, and opens **Video settings**.

Describe the opening image and select saved RefMods or RefPacks if needed. **Render First Frame** runs a 22-frame Pika render at 24 fps and saves its first frame as a PNG. Optional MiniMax H3 LoRAs shape that image at the strengths you set. **Use in Generate Video** loads the PNG and clears the selected references, so you can animate its visible characters and setting with regular generation or Turbo Draft. The PNG can be reused for multiple clips. Sound and motion references require their own conditioning if you want to carry them into a video.

Open **LoRAs (optional)** to select up to two additional MiniMax H3 video adapters and set their strengths independently. Use **Browse for LoRA** and **Link LoRA** on the PC to reuse a local `.safetensors` file in place. Files already under `models/loras` appear with **Refresh LoRA list**. Choose **No LoRA** to clear a slot. The selected adapters affect both generation and optional refinement. A strength of zero skips the adapter. Choose **Custom steps** when using your own speed LoRA.

Choose the RefMods for this generation. Beside **Scene and sound**, click a RefMod-name shortcut to insert a tag such as `<character_alex_visual>` at the cursor. The shortcut uses the selected file name without `.safetensors`; bundle members use their saved reference names. Audio shortcuts insert `Using the exact voice, tone, and vocal characteristics from <voice_refmod_name>`. The numbered reference map remains visible to show the selection order. Include motion, camera direction, dialogue, SFX, and music. Optional first/last images provide keyframes. A shared strength and retention control adjust the chosen references.

Click **Generate Video** for the first submission. While it runs, change the prompt or settings and click **Add to queue**. Each submission saves its inputs and seed, and the app runs them in order on one GPU. Every finished clip appears in the thumbnail strip, newest first, including the clip in the main player. Click a thumbnail to select it. Each newly finished clip becomes the active video in the main player. All thumbnails stay in the strip, and you can click any one to view it.

The **Generation queue** box beneath the clip thumbnails shows the running submission and waiting positions. Use **Remove** on a waiting row or **Stop current job** to stop the active worker. Open **Recent submissions** for the last 20. Closing the browser leaves the queue running. After an app restart, waiting submissions resume and an interrupted generation restarts automatically with its saved prompt, seed and inputs. Completed batch clips are kept, and the unfinished clip restarts from the beginning. Jobs explicitly stopped or cancelled stay stopped.

Choose **Run again** on a recent submission to queue a fresh generation with its saved prompt, seed, models, references and settings. Saved outputs from the earlier submission stay in the gallery.

Use the small **↑ / ↓** buttons on each selected RefMod label to move it earlier or later. The selected labels move into their new order. Double-click a selected label, or focus it and press **Enter**, to choose one replacement. Choosing a RefMod that is already selected swaps their positions. **Alt + Arrow keys** also reorder focused labels. Prompt labels and reference shortcuts follow that order. The order is saved for the workspace and applies to future submissions.

The progress bar estimates completion of the whole submission, including every video in a batch. It shows elapsed time and estimated time remaining. Estimates use saved timings from matching render settings and update with live sampling speed. The first run shows **Estimating time left** until timing data is available. Loading, refinement, decoding and saving count toward the bar. Estimates can change as the PC's speed changes.

Double-click a finished thumbnail or the main video, or select **View project details**. This shows the prompt, model, seed, output length, dimensions, and timing. New clips record individual render times; job time excludes time spent waiting in the queue. Older clips show the information that is available. **Reuse these settings** fills in the form for one clip using its actual seed. Review or edit the form, then click **Generate Video** yourself. **Close details** leaves the form alone.

Click **Reuse prompt & settings** beneath the active player to restore its prompt, ordered RefMods, LoRAs, seed mode, model, dimensions, duration, sampling and upscale settings, frame inputs and batch count. Random stays random. An explicitly numbered seed restores the active clip's seed. The actual generated seed is always available in project details. Review the restored form before submitting.

**Thumbnails shown** offers 1 to 20 clips per page or **All**. Use **Previous** and **Next** below the thumbnails to browse every saved clip without changing the active video. The browser remembers your choice. New clips become active and return the thumbnails to the first page. On narrow screens, the player and gallery stack below the generation controls. Click **×** on a thumbnail or **× Delete current video** under the player and confirm to send that MP4 directly to the Windows Recycle Bin. Use **Restore** in the Recycle Bin to return it to the gallery. The **Settings → Output gallery → Send deleted videos to the Windows Recycle Bin** checkbox applies only to Refmod. Uncheck it if you prefer to move clips to `outputs/Deleted videos/`.

Click **☆** on a thumbnail or **☆ Favorite** beneath the player to save an output as a favorite. Click the filled star to remove it. Choose **Show → Favorites** to browse only starred clips; pagination and Continuous play use that filtered list. Favorites are saved with the workspace across app restarts. Filtering leaves the active video in the player.

Turn on **Loop playback** to repeat the selected video in the main player. The player remembers this setting when you switch clips or refresh.

Turn on **Continuous play** to advance through saved videos in gallery order, wrapping to the first after the last. It includes videos beyond the visible thumbnail limit. Selecting Continuous play switches off Loop playback, and selecting Loop playback switches off Continuous play.

Select the checkbox on each output thumbnail, or click **Add to lineup** beneath the player. The **Shot lineup** box keeps your selection across pages, filters and app restarts. Move shots with **↑ / ↓**, remove individual shots, or use **Clear lineup & preview** to reset the selection and stitched preview. These actions leave the original videos intact. **Play lineup** plays the selected shots in order and stops after the last; **Stop lineup** pauses playback.

Click **Stitch lineup into MP4** to combine at least two shots into one downloadable video. The export uses the first shot’s canvas at 24 fps, fits other aspect ratios with padding, keeps their audio and fills missing audio with silence. Exports and their shot-order receipts are saved in `outputs/Stitched videos/`. The latest export preview and download return when the app opens again. **Clear stitched preview** dismisses just that preview while keeping your shot selection. Both clear controls leave exported MP4 files saved on disk, and cleared previews stay dismissed after restarting.

To export the selected video as a looping GIF, optionally open **GIF caption (optional)** and enter a bottom caption. Choose **Arial**, **Times New Roman**, or **Courier New**; captions wrap to fit and appear over a dark background. Leave the caption blank for the original video without text. Click **Convert to GIF**, then **Preview GIF** or **Download GIF**. GIFs contain the full clip without audio and are saved in `outputs/GIFs/` at up to 12 frames per second and 640 pixels on the longest side. The original video stays in the gallery.

Turbo uses the supplied workflow's FL2V eight-step adapter, `res_multistep` sampler, simple schedule, and 12/3 video/audio sigma shifts. The seed defaults to **Random**. Leave it blank for a fresh seed on every Generate, or enter a number to reuse it across runs and reloads. The generated seed appears in the result details. Sequential videos increment the starting seed within a batch.

Inference duration snaps upward to `17k+5` frames at 24 fps. New exports are trimmed, with their audio, to the requested duration rounded to the nearest frame. For example, a one-second request samples 39 frames but exports 24 frames (1.00 s); a three-second request samples 73 and exports 72 frames (3.00 s). Long durations are accepted but are not a promise of quality or memory compatibility outside the model's trained range.

Optional upscale uses the same learned LBH latent-upscaler weights through the native Comfy inference implementation. It applies a matching FL2VA DMD adapter and the 2K refiner to a fresh base, then uses the final requested steps of the eight-step schedule. Audio is masked during refinement and the original audio latent is retained. Default upscale target is 1.2 megapixels; this is an area target, not a promise of exactly 2× width and height.

The supplied graph's disconnected refinement branch and incompatible DMD variant are explained in `WORKFLOW-ANALYSIS.md`. Experimental sparse attention and graphical monitoring/debug nodes are not required by this app.

## Files and controls

- `outputs/`: generated MP4 files, each with a unique filename.
- `models/refmods/`: reusable RefMod files.
- `jobs/<job-id>/`: durable input copies, request JSON, final status, and worker log.
- `jobs/workspaces/`: browser-workspace state. Reopening the same origin restores the last job and selected generation controls. Browser storage identifies the workspace; changing origin creates a different workspace.
- `settings.json`: phone access and gallery settings; keep private.
- `model-links.json`: local model paths; keep private.

Only one worker runs at a time across the local and phone interfaces. Stop terminates only that job's owned process tree. Each inference worker exits after its job, releasing its models. A failed job preserves its input files and diagnostic log. Ctrl+Enter invokes the visible Create/Generate action. Stop server requires confirmation and refuses while a job is active.

Phone access is optional and off by default. Settings can enable a separate LAN interface on ports 7910–7919, with an optional username/password. A blank password disables remote authentication. The local loopback interface stays login-free. Model management is restricted to the local interface. The PC performs all generation and must stay on. No public tunnel is started.

## Upstream sources

- [ComfyUI](https://github.com/Comfy-Org/ComfyUI), commit `1332fabfcc507aa7c548cd5152071ed494c207e8` — GPL-3.0.
- [ComfyUI-MiniMaxH3Mod](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod), commit `517e8c419a8584fbf69fceb487bc39d83e6a6ec8` — MIT.
- [MiniMax H3 model files](https://huggingface.co/Comfy-Org/MiniMax-H3).
- [Latent upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler).
- [DMD adapters](https://huggingface.co/drbaph/MiniMax-H3-Turbo-Lora-ComfyUI).
- [LightX2V Fast Preview adapter and recommended settings](https://huggingface.co/lightx2v/Minimax-h3-Turbo/discussions/52).
- [Refiner](https://huggingface.co/Kijai/MiniMax-H3-experimental).

See `THIRD-PARTY-NOTICES.md` and bundled upstream licenses. Model licenses remain separate.

## Delete saved RefMods

Open the **RefMod library** tab on the PC, select one or more files, tick the Recycle Bin confirmation and choose **Delete selected RefMods**. Files go through the same recoverable Windows Recycle Bin operation as output deletion. RefMods needed by running or queued generations are protected. The generation selector refreshes and retains its other selected references. This does not alter Windows Recycle Bin settings.

## FaceFix

Select a gallery clip in Generate Video or upload an MP4 in the FaceFix tab, then click **Fix faces in video**. Downloads a separate MP4 from the completed job. Uses the active H3 base, the video VAE, text encoder and 8-step Turbo adapter. The face detector is included. No ComfyUI server or separate upscaler is required.

FaceFix follows one detected face per shot, starting with the largest. It processes moving 384-pixel crops in groups of up to 22 frames, applies two low-noise H3 sampling steps and blends the result back. Frames without a match pass through. The original audio streams are copied. Very small, turned or obscured faces may be missed. If two subjects cross, check the result for tracking changes.

## RefPacks

Open **Create RefPack**, select Photos, Video, Audio or Import, supply the files and a name, and click **Save RefPack**. A photo pack accepts one or several views. Video and audio use the requested leading duration. To include a video's soundtrack, also create an audio pack from the video. Import accepts an upstream individual pack or self-contained reference scene.

In **Generate Video**, refresh RefPacks, select them in prompt order with your chosen generation preset. Use roles such as `<Character 1>` and `<Outfit 1>`. To reuse the combination, enter a scene name and save the selected packs together. When mixing RefPacks and RefMods, pack references come first and the RefMod labels continue their numbering. Role prefixes on individual library filenames are used when assembling a shot; saved scenes embed their roles internally. RefPack files live in models/refpacks.


### Resident models and Quick version

Matching generation jobs reuse one worker and its loaded model and LoRA weights in RAM. Models move between RAM and VRAM during encoding, sampling and decoding. Changing the preset, checkpoint or LoRA settings reloads the worker. Stop, shutdown, or Settings / App controls / Release loaded models frees it.

Quick version, directly below Generate Video, uses the chosen preset at half width and height rounded to the model grid (about one quarter as many pixels). It retains duration, references and LoRAs, halves the upscale canvas too when enabled, and preserves full-size form settings.

### Drive video with audio

In Generate Video, open **Drive video with audio**, add a song or dialogue recording, and set its start time in seconds. Use a saved visual RefMod, a RefPack, or a portrait to guide the subject. The selected recording drives the video and is included in the exported clip. A saved visual RefMod can be used without uploading a portrait. The automatic preset routes these jobs through its reference model.

### Turbo Fusion

The local Admin tab adds or removes the optional 4-step and 8-step Turbo Fusion adapters. Full is 5.22 GB per adapter and Lite r32 is 0.82 GB. Each uses the shared Ref2VA checkpoint, encoder and VAEs. Add verifies downloads or restores an archived copy. Remove moves a managed adapter into models/removed, or unlinks an externally managed file. Archiving retains its disk space. To reclaim disk space, select the permanent deletion checkbox before clicking Remove.

Choose a Turbo Fusion preset under Generate Video. The native INT8 path uses the pruned ComfyUI adapter, Euler, video shift 12 and audio shift 3. Select the usual RefMods, RefPacks, endpoint frames and performance audio as needed.

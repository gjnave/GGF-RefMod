"""Optional two-step pi-H3 worker with the Plato 2B text encoder."""

from pathlib import Path

import config as cfg


PRESET = "turbo_draft"
MODEL_KEYS = ("draft_pi", "draft_encoder", "draft_key")
SHARED_KEYS = ("base", "video_vae", "audio_vae")
RUNTIME = cfg.APP / "runtime" / "turbo-draft-v1"
SOURCES = {
    "comfy": ("Comfy-Org/ComfyUI", "7c78b5641ab2d6cb7f7766a183a8a43a59de0a8b",
              "2a978f7304df1a74b68d9f5c6a13ad543b0f9c287472879c033a5b7dfd74cce2", 13816399),
    "piflow": ("Lakonik/ComfyUI-piFlow", "4355cc47944e3dbfb175d5f4be3f5af0cfdc08f1",
               "4994e6700418c0a2d870e1ee382db31e8aa19d0e12b533d8957ce3654843d4a2", 10777477),
    "plato": ("alisson-anjos/ComfyUI-H3-Text-Encoders", "cd99a1b79d35e677ee212d8937cd83cd5d458624",
              "508eaa0b3086b5381a19b3a38977a474800fdaccb61a26503bd48381a6f58b1d", 45413506),
}
ENTRYPOINTS = {"comfy": "nodes.py", "piflow": "lakonlab_loaders.py", "plato": "nodes.py"}
NOTE = (
    "**Turbo Draft** uses two-step pi-H3 sampling and the smaller Plato encoder. "
    "Text, RefMods, RefPacks, endpoint frames, LoRAs and upscale use the shared input pipeline. "
    "Extra references and upscale add processing time; two-step results may follow references less closely. "
    "Install the optional set in Settings. Up to about 7 GB extra when the shared H3 models are installed."
)


def base_path():
    spec = cfg.FILES["base"]
    linked = cfg.model_file("base")
    if linked.is_file() and linked.stat().st_size == spec["size"]:
        return linked
    return cfg.MODELS / spec["path"]


def model_ready(key):
    path = base_path() if key == "base" else cfg.model_file(key)
    return bool(cfg.matching_model_specs(path, cfg.FILES[key]))


def source_ready(name):
    folder = RUNTIME / name
    receipt = folder / ".verified"
    return (folder.joinpath(ENTRYPOINTS[name]).is_file() and receipt.is_file()
            and receipt.read_text(encoding="ascii").strip() == SOURCES[name][2])


def missing_bytes():
    return sum(cfg.FILES[key]["size"] for key in (*SHARED_KEYS, *MODEL_KEYS) if not model_ready(key)) + sum(
        spec[3] for name, spec in SOURCES.items() if not source_ready(name))


def validate(request, assets=True):
    if request.get("preset") != PRESET:
        return
    if request["video_profile"]["active"] != "MiniMax H3 INT8":
        raise ValueError("Choose the native MiniMax H3 INT8 model for Turbo Draft.")
    if assets and (missing_bytes() or not all(source_ready(name) for name in SOURCES)):
        raise ValueError("Open Settings, choose Turbo Draft, and click Download missing models.")
    if assets and request.get('upscale'):
        cfg.require_models(['upscaler','dmd','refiner'])


def install_sources(verify_only, job):
    """Install archives in separate pinned directories, preserving prior attempts."""
    import shutil
    import time
    from urllib.request import urlopen
    from zipfile import ZipFile
    from download_models import digest
    from model_transfer import stop_requested

    RUNTIME.mkdir(parents=True, exist_ok=True)
    for name, (repo, revision, sha, size) in SOURCES.items():
        archive = RUNTIME / f"{name}-{revision}.zip"
        if stop_requested(job):
            raise InterruptedError("Runtime download stopped.")
        if not archive.is_file() or archive.stat().st_size != size or digest(archive) != sha:
            if verify_only:
                raise ValueError(f"Missing or invalid Turbo Draft runtime archive: {name}.")
            print(f"Downloading Turbo Draft runtime: {name}", flush=True)
            temporary = RUNTIME / f"{name}-{time.time_ns()}.partial"
            with urlopen(f"https://codeload.github.com/{repo}/zip/{revision}", timeout=35) as response:
                with temporary.open("xb") as output:
                    remaining = size
                    while remaining:
                        if stop_requested(job):
                            raise InterruptedError("Runtime download stopped.")
                        block = response.read(min(remaining, 1024 * 1024))
                        if not block:
                            raise ValueError(f"Incomplete Turbo Draft runtime archive: {name}.")
                        output.write(block)
                        remaining -= len(block)
                    if response.read(1):
                        raise ValueError(f"Unexpected Turbo Draft runtime archive size: {name}.")
            if digest(temporary) != sha:
                raise ValueError(f"Turbo Draft runtime archive failed SHA-256 verification: {name}.")
            if archive.exists():
                archive.rename(archive.with_suffix(f".preserved-{time.time_ns()}.zip"))
            temporary.rename(archive)

        if source_ready(name):
            continue
        if verify_only:
            raise ValueError(f"Repair the Turbo Draft runtime in Settings: {name}.")
        staging = RUNTIME / f"{name}-staging-{time.time_ns()}"
        staging.mkdir()
        with ZipFile(archive) as package:
            for member in package.infolist():
                parts = Path(member.filename).parts
                child = staging.joinpath(*parts[1:]).resolve()
                if not child.is_relative_to(staging.resolve()):
                    raise ValueError("Invalid Turbo Draft runtime archive path.")
                if member.is_dir():
                    child.mkdir(parents=True, exist_ok=True)
                else:
                    child.parent.mkdir(parents=True, exist_ok=True)
                    with package.open(member) as source, child.open("xb") as output:
                        shutil.copyfileobj(source, output)
        if not (staging / ENTRYPOINTS[name]).is_file():
            raise ValueError(f"Incomplete Turbo Draft runtime: {name}.")
        (staging / ".verified").write_text(sha, encoding="ascii")
        target = RUNTIME / name
        if target.exists():
            target.rename(RUNTIME / f"{name}-preserved-{time.time_ns()}")
        staging.rename(target)


def boot(emit, request=None):
    import importlib
    import sys

    sys.path[:0] = [str(RUNTIME / "comfy"), str(RUNTIME), str(cfg.APP/'vendor')]
    import torch
    import comfy.sd
    import comfy.utils
    import folder_paths
    import nodes
    from comfy_extras import nodes_custom_sampler as sampling
    from comfy_extras import nodes_minimax_h3 as h3
    from comfy_extras import nodes_video as video
    from comfy_extras import nodes_hunyuan as upscale
    import refmod.nodes as ref
    import video_loras

    for key, category in (("draft_pi", "loras"), ("draft_encoder", "text_encoders"),
                          ("video_vae", "vae"), ("audio_vae", "vae")):
        folder_paths.add_model_folder_path(category, str(cfg.model_file(key).parent), is_default=True)
    for key in ('upscaler','dmd','refiner'):
        folder_paths.add_model_folder_path(cfg.FILES[key]['path'].split('/')[0],str(cfg.model_file(key).parent),is_default=True)
    plugin = importlib.import_module("piflow").NODE_CLASS_MAPPINGS
    plato = importlib.import_module("plato.nodes")
    comfy.utils.set_progress_bar_global_hook(
        lambda value, total, preview=None, **kw: emit("progress", value=value, total=total))
    checkpoint = base_path()
    model = comfy.sd.load_diffusion_model(str(checkpoint))
    base = video_loras.apply(model,(request or {}).get('loras',[]),lambda message:emit('stage',message=message))
    model = plugin["Load LakonLab Adapter"]().load_adapter(base, cfg.model_name("draft_pi"), 1.0)[0]
    model = h3.MiniMaxH3SigmaShift.execute(model, 12.0, 3.0)[0]
    sigmas = plugin["pi-Flow Scheduler"]().get_sigmas(model, 2, 0.0, 0.93, 0.6)[0]
    clip = nodes.CLIPLoader().load_clip(cfg.model_name("draft_encoder"), "qwen_image", "default")[0]
    key = cfg.model_file("draft_key")
    clip = plato.PlatosKeyPatchCLIP().patch(clip, key.name, key_path_override=str(key))[0]
    vae = nodes.VAELoader().load_vae(cfg.model_name("video_vae"))[0]
    audio_vae = nodes.VAELoader().load_vae(cfg.model_name("audio_vae"))[0]
    shared=(torch,nodes,ref,h3,sampling,upscale,video)
    return (torch, h3, sampling, video, plugin["DWD Decode"](), model, sigmas, clip, vae, audio_vae, checkpoint,base,shared)


def generate(request, engine, worker):
    import comfy.model_management as mm
    from comfy_extras.nodes_audio import vae_decode_audio

    torch, h3, sampling, video, decoder, model, sigmas, clip, vae, audio_vae, checkpoint,base,shared = engine
    first = worker.load_image(request["first_frame"]) if request.get("first_frame") else None
    last = worker.load_image(request['last_frame']) if request.get('last_frame') else None
    mods = worker.load_mods(request.get('mods',[]),request.get('strengths',[]))
    target = str(worker.prepare_video_output(request["output_name"]))
    with torch.no_grad():
        worker.emit("stage", message="Encoding prompt and references", phase="encode")
        model,positive,latent,report,reference_kinds=worker.prepare_conditioning(
            request,shared,model,clip,vae,audio_vae,mods,first,last,PRESET)
        latent,performance_audio=worker.lock_performance_audio(request,latent,audio_vae)
        noise = sampling.RandomNoise.execute(request["seed"])[0]
        sampler = sampling.KSamplerSelect.execute("euler")[0]
        guider = sampling.BasicGuider.execute(model, positive)[0]
        worker.emit("stage", message="Generating Turbo Draft (2 steps)", phase="sample")
        sampled = sampling.SamplerCustomAdvanced.execute(noise, guider, sampler, sigmas, latent)[0]
        if request.get('upscale'):
            sampled=worker.refine_latents(request,shared,base,positive,sampled,noise,first,last,PRESET,vae)
        mm.unload_all_models()
        worker.emit("stage", message="Collecting pi-H3 video frames", phase="decode_video")
        images = shared[1].VAEDecode().decode(vae,sampled)[0] if request.get('upscale') else decoder.decode(sampled)[0]
        if performance_audio is None:
            worker.emit("stage", message="Decoding audio", phase="decode_audio")
            performance_audio=vae_decode_audio(audio_vae,sampled)
        audio=performance_audio
        images, audio = worker.trim_output(request, images, audio)
        worker.emit("stage", message="Saving MP4", phase="save")
        output = video.CreateVideo.execute(images, 24.0, audio, bit_depth=8, color_space="sRGB")[0]
        output.save_to(target, metadata={"prompt": request["prompt"], "seed": str(request["seed"]),
                                         "preset": cfg.PRESETS[PRESET][0]})
    frames, height, width, _ = images.shape
    record = dict(model=request["video_profile"]["active"], checkpoint=checkpoint.name,
                  checkpoint_bytes=checkpoint.stat().st_size, seed=str(request["seed"]),
                  frames=frames, width=width, height=height, fps=24,
                  sampling_frames=request["frames"], reference_kinds=reference_kinds, sampler="euler",
                  encoder=cfg.model_name("draft_encoder"), adapter=cfg.model_name("draft_pi"),
                  torch_peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20))
    from refmod.prompt import reference_map
    return dict(video=target, files=[target], seed=request["seed"], frames=frames, record=record,
                reference_map=report or reference_map(mods), details=f"Saved {frames} frames at 24 fps with Turbo Draft. Seed {request['seed']}.")

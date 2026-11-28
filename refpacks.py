"""BExplains RefPacks in the app-owned H3 worker."""
from pathlib import Path
import uuid
from config import MODELS, model_name, safe_name, require_models

ROOT = MODELS / 'refpacks'
ROLES = ('character','item','outfit','location','style','motion','video','audio','reference','subject')


def choices():
    return sorted(p.name for p in ROOT.glob('*.safetensors'))


def pack_path(name):
    if not isinstance(name, str) or name not in choices():
        raise ValueError('Refresh packs and select an available file.')
    path = (ROOT / name).resolve()
    if path.parent != ROOT.resolve():
        raise ValueError('Invalid RefPack path.')
    return path


def reference_counts(names):
    """Read reference counts without loading tensors or booting inference."""
    import json
    from collections import Counter
    from safetensors import safe_open
    counts=Counter()
    for name in names or []:
        with safe_open(str(pack_path(name)),framework='numpy') as f:
            meta=f.metadata() or {}
        if 'bexplains_references' in meta:
            groups=json.loads(meta['bexplains_references'])['groups']
        else:
            groups=[json.loads(meta['bexplains_refpack'])]
        counts.update(e['kind'] for group in groups for e in group['entries'])
    return counts


def modules():
    import bexplains_refpacks
    from h3_refpacks import nodes
    from bexplains_refpacks import storage, core
    return nodes, storage, core


def video_frames(path, seconds):
    import av, torch, cv2
    import numpy as np
    frames = []
    with av.open(path) as src:
        stream = src.streams.video[0]
        previous = start = None
        for i, frame in enumerate(src.decode(stream)):
            timestamp = float(frame.time) if frame.time is not None else i / float(stream.average_rate or 24)
            if start is None:
                start = timestamp
            elapsed = timestamp - start
            while previous is not None and len(frames)/24 < min(seconds, elapsed)-1e-8:
                frames.append(previous)
            if elapsed >= seconds:
                break
            rgb = frame.to_ndarray(format='rgb24')
            h,w = rgb.shape[:2]
            scale = min(1, (300000/(h*w))**0.5)
            previous = cv2.resize(rgb,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
        if previous is not None and len(frames)<round(seconds*24):
            frames.append(previous)
    if len(frames)<2:
        raise ValueError('Video reference needs at least two frames.')
    return torch.from_numpy(np.stack(frames)).float().div_(255)


def create(req, engine):
    import av, torch
    import numpy as np
    from core_worker import load_image
    nodes, storage, core = modules()
    role, name, paths = req['role'], req['name'], req['media']
    if role not in ROLES or not paths:
        raise ValueError('Select a role and reference media.')
    kind = req['pack_kind']
    if kind != 'Photos' and len(paths)!=1:
        raise ValueError('Select one video, audio clip or saved pack.')
    if kind == 'Import':
        from safetensors import safe_open
        with safe_open(paths[0],framework='pt') as f:
            scene = storage.REFERENCES_META_KEY in (f.metadata() or {})
        if scene:
            references = storage.load_references(paths[0])
        else:
            pack = storage.load_pack(paths[0])
    else:
        scene = False
        key = 'audio_vae' if kind=='Audio' else 'video_vae'
        require_models([key])
        vae = engine[1].VAELoader().load_vae(model_name(key))[0]
        with torch.no_grad():
            if kind == 'Photos':
                pack = None
                for path in paths:
                    item = nodes.BExplainsH3EncodeImages().encode(vae,load_image(path),name)[0]
                    if pack is None:
                        pack = item
                    else:
                        pack['entries'].extend(item['entries'])
            elif kind == 'Video':
                frames = video_frames(paths[0],req['seconds'])
                pack = nodes.BExplainsH3EncodeVideo().encode(vae,frames,24,name,0.3,'pad final frame')[0]
            elif kind == 'Audio':
                limit = round(req['seconds']*32000)
                chunks = []
                count = 0
                with av.open(paths[0]) as src:
                    resampler = av.AudioResampler(format='fltp',layout='stereo',rate=32000)
                    for frame in src.decode(audio=0):
                        for out in resampler.resample(frame):
                            chunks.append(out.to_ndarray())
                            count += out.samples
                        if count >= limit:
                            break
                if not chunks:
                    raise ValueError('Audio reference is empty.')
                waveform = torch.from_numpy(np.concatenate(chunks,axis=1)[:,:limit])[None]
                pack = nodes.BExplainsH3EncodeAudio().encode(vae,dict(waveform=waveform,sample_rate=32000),name)[0]
            else:
                raise ValueError('Unknown media type.')
    stem = safe_name(name)+'-'+uuid.uuid4().hex[:8]
    if scene:
        dest = ROOT / (stem+'.references.safetensors')
        storage.save_references(references,dest)
    else:
        core.add_pack(pack,role=role)
        dest = ROOT / (role+'--'+stem+'.safetensors')
        storage.save_pack(pack,dest)
    import reference_library
    reference_library.save_preview('RefPacks',[str(dest)],paths)
    return dict(files=[str(dest)],details='Saved '+dest.name)


def reference_set(names):
    nodes, storage, core = modules()
    sets = []
    for name in names:
        path = pack_path(name)
        if name.endswith('.references.safetensors'):
            sets.append(storage.load_references(path))
        else:
            role = name.split('--')[0]
            sets.append(core.add_pack(storage.load_pack(path),role=role if role in ROLES else 'reference'))
    return sets[0] if len(sets) == 1 else core.merge_bundles(sets)


def save_scene(req):
    _, storage, _ = modules()
    refs = reference_set(req['refpacks'])
    dest = ROOT / (safe_name(req['name'])+'-'+uuid.uuid4().hex[:8]+'.references.safetensors')
    storage.save_references(refs,dest)
    return dict(files=[str(dest)],details='Saved scene '+dest.name)


def condition(names, model, clip, vae, request):
    nodes, _, _ = modules()
    refs = reference_set(names)
    return nodes.BExplainsH3RefPackConditioning().compile(model,clip,refs,request['prompt'],'',
        request['width'],request['height'],request['frames'],True,vae=vae,log_performance=False,generation_mode='Video',
        allow_raw_prompt=True,extra_labels=request.get('extra_reference_labels'))

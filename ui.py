from __future__ import annotations
import base64, html, json, os, re, shutil, socket, threading, time, uuid
from pathlib import Path
import gradio as gr
import config as cfg
import runtime
import reference_library
import worker_recovery
import refpacks
import video_profile
import video_loras
import pika_profile
import turbo_draft
import project_history
import generation_eta
import app_updates
import media_previews as previews
from urllib.parse import quote
from functools import lru_cache

CSS=(cfg.APP/'assets/theme.css').read_text(encoding='utf-8')+'''
.gradio-container {font-family: 'Segoe UI',Arial,sans-serif!important; max-width:1400px!important; padding:clamp(10px,2vw,24px)!important}
.gradio-container :is(textarea,input:not([type]),input[type="text"],input[type="number"],input[type="password"],select) {font-size:16px}
.ggf-hero-logo {width:96px;height:96px}.ggf-hero {grid-template-columns:1fr 280px 96px;padding:20px 24px}
#activity {border:1px solid #344b6e;background:#111c2f;border-radius:10px;padding:12px 16px;min-height:52px}
.main-action {min-height:54px!important;font-size:18px!important;font-weight:750!important}
.status-note {color:#9db0cc;font-size:14px}.ggf-footer {color:#9db0cc;text-align:center;padding:16px}
.model-grid {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,280px),1fr));gap:10px}
.model-card {background:#111c2f;border:1px solid #2a3b56;border-radius:10px;padding:14px;min-width:0}
.model-card strong {color:#e8eef9}.model-card p {color:#9db0cc;margin:5px 0;overflow-wrap:anywhere;font-size:12px}
.model-card .missing {color:#f5b942}.model-card .installed {color:#80dca5}
.upload-previews {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,210px),1fr));gap:10px}
.upload-previews figure {margin:0;padding:8px;border:1px solid #344b6e;border-radius:8px;background:#091425}
.upload-previews img,.upload-previews video {width:100%;height:clamp(180px,26vw,300px);object-fit:contain;background:#07101f;display:block}
.upload-previews audio {width:100%;display:block}.upload-previews figcaption {color:#e8eef9;overflow-wrap:anywhere;margin-top:6px}
button:disabled {background:#25344a!important;color:#9db0cc!important}
.gradio-container button:not([role="tab"]):hover {background:#274266!important;color:#e8eef9!important}
.gradio-container button.primary:hover {background:#ffd16e!important;color:#091425!important}
.live-dot {display:inline-block;width:10px;height:10px;border-radius:50%;background:#f5b942;margin-right:10px;animation:ggf-pulse 1s infinite alternate}
@keyframes ggf-pulse {to{opacity:.25}}
@media(max-width:680px){.ggf-hero{grid-template-columns:1fr 70px}.ggf-hero-logo{width:70px;height:70px}.ggf-hero-slogan{display:none}}
'''
RESTORE_JS='''() => { let key=localStorage.getItem('minimax-refmod-workspace'); if(!/^[a-f0-9]{32}$/.test(key||'')){key=crypto.randomUUID().replaceAll('-','');localStorage.setItem('minimax-refmod-workspace',key);} if(!window.__minimaxKeyHandler){window.__minimaxKeyHandler=true; document.addEventListener('keydown', e=>{if(e.ctrlKey && e.key==='Enter' && !e.repeat){const b=[...document.querySelectorAll('.main-action button,button.main-action')].find(x=>x.offsetParent!==null&&!x.disabled);if(b){e.preventDefault();b.click();}}});} return [key];}'''
SERVERS=[]

def theme():
    values={}
    colors={'body_background_fill':'#07101f','body_text_color':'#e8eef9','block_background_fill':'#111c2f','block_border_color':'#2a3b56','block_label_background_fill':'#111c2f','block_label_text_color':'#e8eef9','block_title_text_color':'#e8eef9','input_background_fill':'#091425','input_border_color':'#3a4f70','input_placeholder_color':'#9db0cc','button_primary_background_fill':'#f5b942','button_primary_text_color':'#091425','button_secondary_background_fill':'#192d47','button_secondary_text_color':'#e8eef9'}
    for k,v in colors.items():values[k]=v;values[k+'_dark']=v
    return gr.themes.Base().set(**values)

MODEL_SETS = {
    pika_profile.DEFAULT_DOWNLOAD: (
        'Regular video · default', 'Generate video and audio from prompts, frames, RefMods, or RefPacks.',
        ('base','pika_base','encoder','video_vae','audio_vae','pika_fl2va','pika_ref2va')),
    'Turbo Draft': (
        'Turbo Draft · optional', 'Two-step video with pi-H3 and Plato, using the shared reference and frame inputs; about 7 GB extra with shared models installed.',
        (*turbo_draft.SHARED_KEYS, *turbo_draft.MODEL_KEYS)),
    'RefMod creator — 5.8 GB': (
        'Reference creator', 'Create reusable RefMods from photos, clips, or audio.',
        ('video_vae','audio_vae')),
    'Creator + video + upscale — 47.6 GB': (
        '8-step Turbo + upscale', 'Use the existing 8-step Turbo preset and add the models for video upscale and refinement.',
        ('base','encoder','video_vae','audio_vae','turbo','upscaler','refiner','dmd')),
    cfg.FAST_DOWNLOAD: (
        'Fast Preview · 4 steps', 'Add the existing four-step preview adapter to the regular video model.',
        ('fast_preview',)),
    pika_profile.DOWNLOAD: (
        'Regular video · frames only', 'Generate from prompts or opening and ending frames with six-step Pika.',
        ('base','encoder','video_vae','audio_vae','pika_fl2va')),
    pika_profile.REFERENCE_DOWNLOAD: (
        'Regular video · references only', 'Generate with saved image, video, or audio references using six-step Pika.',
        ('pika_base','encoder','video_vae','audio_vae','pika_ref2va')),
}

for key, spec in cfg.FUSION_PRESETS.items():
    MODEL_SETS[key] = (spec[0], 'Optional Ref2VA adapter with shared H3 models.',
                       ('pika_base','encoder','video_vae','audio_vae',key))


def installed_fusion():
    return [key for key in cfg.FUSION_PRESETS
            if cfg.matching_model_specs(cfg.model_file(key),cfg.FILES[key])]

PRESET_GROUPS = {
    'Auto': [('pika_auto', 'Pika Flex Auto')],
    'Fast': [('fusion_4_lite', 'Fusion 4-step Lite'), ('fusion_4_full', 'Fusion 4-step Full'),
             ('turbo_draft', 'Turbo Draft · pi-H3 + Plato (2 steps)'), ('fast', 'Fast Preview')],
    'Quality': [('fusion_8_full', 'Fusion 8-step Full'), ('fusion_8_lite', 'Fusion 8-step Lite'),
                ('turbo', 'Turbo 8-step')],
    'Custom': [('pika', 'Pika Text / Frames'), ('pika_refs', 'Pika References'), ('custom', 'Custom Steps')],
}

def preset_choices(installed):
    return [(label,key) for choices in PRESET_GROUPS.values() for key,label in choices
            if key not in cfg.FUSION_PRESETS or key in installed]


def refresh_fusion_presets(selected, previous):
    installed = installed_fusion()
    if installed == previous:
        return gr.skip(), gr.skip()
    if selected in cfg.FUSION_PRESETS and selected not in installed:
        selected = cfg.DEFAULT_PRESET
    return gr.update(choices=preset_choices(installed),value=selected), installed

def fusion_status_text(key):
    spec = cfg.FILES[key]
    if cfg.matching_model_specs(cfg.model_file(key), spec):
        return f'Installed ({spec["size"]/1e9:.2f} GB)'
    if (cfg.MODELS/'removed'/spec['path']).is_file():
        return 'Archived on this PC. Add model restores the adapter.'
    return f'Available to download ({spec["size"]/1e9:.2f} GB)'

def remove_fusion(key, delete_local=False):
    if key not in cfg.FUSION_PRESETS:
        raise ValueError('Choose a Turbo Fusion adapter.')
    with runtime.LOCK:
        if runtime.is_busy() or runtime.PENDING:
            raise ValueError('Wait for queued jobs and model operations to finish.')
        path = cfg.MODELS / cfg.FILES[key]['path']
        archived = cfg.MODELS / 'removed' / cfg.FILES[key]['path']
        links = cfg.model_links()
        # Windows cannot move a weight file still mapped by the idle worker.
        if path.exists():
            runtime.persistent_worker.close()
        if delete_local:
            managed = [p for p in (path,archived) if p.exists()]
            for candidate in managed:
                if not candidate.resolve().is_relative_to(cfg.MODELS.resolve()):
                    raise ValueError('This file is outside the managed models folder.')
            for candidate in managed:
                candidate.unlink()
        elif key not in links and not path.exists():
            return 'This adapter is already removed.', model_table()
        elif path.exists():
            archived.parent.mkdir(parents=True, exist_ok=True)
            if archived.exists():
                archived.rename(archived.with_name(archived.name + f'.previous-{time.time_ns()}'))
            path.rename(archived)
        if key in links:
            links.pop(key)
            runtime.write_json(cfg.APP/'model-links.json', links)
        return f'Removed {cfg.PRESETS[key][0]}. Shared models and external files are preserved.', model_table()


def model_table():
    by_key={row['model']:row for row in cfg.model_status()}
    groups=[]
    for choice,(label,description,keys) in MODEL_SETS.items():
        missing=(turbo_draft.missing_bytes()/1e9 if choice=='Turbo Draft' else
                 sum(cfg.FILES[key]['size'] for key in keys if by_key[key]['status']=='Missing or incomplete')/1e9)
        status=f'{missing:.2f} GB to download' if missing else 'Installed'
        state='missing' if missing else 'installed'
        groups.append(f'<div class="model-card"><strong>{html.escape(label)}</strong>'
                      f'<p>{html.escape(description)}</p><p class="{state}">{status}</p></div>')
    rows=[]
    for m in displayed_models():
        cls='missing' if m['status']=='Missing or incomplete' else 'installed'
        filename=Path(m['file']).name
        rows.append(f'<div class="model-card"><strong>{html.escape(filename)}</strong>'
                    f'<p class="{cls}">{m["status"]} · {m["GB"]} GB</p><p>{html.escape(m["file"])}</p></div>')
    return ('<div class="model-grid">'+''.join(groups)+'</div>'
            '<details><summary>Individual model files and paths</summary><div class="model-grid">'+''.join(rows)+'</div></details>')

def displayed_models():
    rows=cfg.model_status()
    profile=video_profile.settings()
    if profile['active']==video_profile.HYBRID:
        try:
            video_profile.linked_path(profile)
            status='Linked · GrizzlyMax INT4 Hybrid'
        except ValueError:
            status='Missing or incomplete'
        base=next(row for row in rows if row['model']=='base')
        base.update(file=profile['path'],status=status,GB=round(video_profile.SIZE/1e9,2))
    return rows

def library():
    return sorted((str(p.relative_to(cfg.LIBRARY)).replace('\\','/') for p in cfg.LIBRARY.rglob('*.safetensors')),key=lambda name:(name.casefold(),name))


def folder_selection(folder, mods, packs):
    mods=[n for n in mods or [] if n in library()]
    packs=[n for n in packs or [] if n in refpacks.choices()]
    return (gr.update(choices=reference_library.filtered('RefMods',folder,mods),value=mods or []),
            gr.update(choices=reference_library.filtered('RefPacks',folder,packs),value=packs or []))


def organize_references(kind,names,folder,remote=False):
    if remote:raise ValueError('Organize references from the PC interface.')
    message=reference_library.assign(kind,names,folder)
    return message,gr.update(choices=reference_library.folders()),gr.update(choices=reference_library.folders())

def metadata(name):
    return pika_profile.reference_metadata(cfg.library_path(name))

def reference_labels(names,strength=1,prompt_target='scene-and-sound',packs=None):
    counts={'image':0,'video':0,'audio':0};labels={'image':'Picture','video':'Video','audio':'Audio'};rows=[]
    counts.update(refpacks.reference_counts(packs))
    buttons=[]
    if names and strength==0:
        return 'No active references at strength 0.',gr.update(value='',visible=False)
    for name in names or []:
        try:
            m=metadata(name)
            members=m.get('refs',m.get('members',[])) if m.get('kind')=='bundle' else [m]
            for ref in members:
                kind=ref.get('kind','image')
                if kind in counts:
                    counts[kind]+=1
                    label=f'{labels[kind]} {counts[kind]}'
                    ref_name=ref.get('name',name)
                    rows.append(f"<{label}> = {ref_name}")
                    prompt_name=Path(str(ref_name)).name.removesuffix('.safetensors') if m.get('kind')=='bundle' else Path(name).stem
                    escaped_name=html.escape(prompt_name,quote=True)
                    buttons.append(f'<button type="button" data-ref="{escaped_name}" data-kind="{kind}" title="{html.escape(label+": "+prompt_name,quote=True)}">{escaped_name}</button>')
        except Exception as e:rows.append(str(e))
    shortcuts=(f'<div data-prompt-target="{html.escape(prompt_target,quote=True)}">'
               '<span>Insert reference</span> '+' '.join(buttons)+'</div>') if buttons else ''
    return '\n'.join(rows) or 'Select RefMods to see their prompt labels.',gr.update(value=shortcuts,visible=bool(buttons))

def first_frame_reference_labels(names,packs=None):
    labels, shortcuts = reference_labels(names, prompt_target='opening-image-prompt',packs=packs)
    return gr.update(value=labels,visible=bool(names)), shortcuts


def reference_selection(names):
    available=library()
    selected=[name for name in names or [] if name in available]
    return gr.update(choices=available,value=selected,interactive=True)


def guarded(fn):
    def run(*args,**kw):
        try:return fn(*args,**kw)
        except Exception as e:raise gr.Error(str(e)) from e
    return run

def reorder_refmods(token,names,event:gr.EventData):
    names=list(names or [])
    name=getattr(event,'name',None)
    direction=getattr(event,'direction',None)
    target_name=getattr(event,'target_name',None)
    if name not in names:
        raise gr.Error('Select a RefMod before reordering it.')
    if target_name in names and target_name!=name:
        names.remove(name)
        target=names.index(target_name)+(1 if getattr(event,'after',False) else 0)
        names.insert(target,name)
    elif direction in (-1,1):
        index=names.index(name)
        target=index+direction
        if 0<=target<len(names):
            names[index],names[target]=names[target],names[index]
    else:
        return gr.skip()
    with runtime.LOCK:
        saved=runtime.load_workspace(token)
        saved.setdefault('controls',{})['selected']=names
        runtime.save_workspace(token,saved)
    return reference_selection(names)

def reference_action(token,names,event:gr.EventData):
    if getattr(event,'action',None)=='replace':
        name=getattr(event,'name',None)
        if name not in (names or []):
            raise gr.Error('Select a RefMod first.')
        return gr.update(interactive=False),gr.update(visible=True),name,gr.update(choices=library(),value=name)
    return reorder_refmods(token,names,event),gr.skip(),gr.skip(),gr.skip()

@guarded
def replace_refmod(token,names,target,replacement):
    names=list(names or [])
    if target not in names or replacement not in library():
        raise ValueError('Select an available RefMod to replace this reference.')
    index=names.index(target)
    if replacement in names:
        other=names.index(replacement)
        names[index],names[other]=names[other],names[index]
    else:
        names[index]=replacement
    with runtime.LOCK:
        saved=runtime.load_workspace(token)
        saved.setdefault('controls',{})['selected']=names
        runtime.save_workspace(token,saved)
    return reference_selection(names),gr.update(visible=False),''

@guarded
def create(token,media,audio,name,mode,concept,description,resolution,pool,latent_frames,refinement,max_tokens,max_frames,audio_seconds,audio_concept,layout):
    if not media and not audio:raise ValueError('Add reference images/videos or an audio reference.')
    if mode not in ('Full Reference','Compressed Reference'):raise ValueError('Choose a reference mode.')
    if concept not in ('identity','clothing','style','pose_motion','background','generic'):raise ValueError('Choose a concept type.')
    cfg.require_models((['video_vae'] if media else [])+(['audio_vae'] if audio else []))
    req=dict(kind='create',media=media or [],audio=audio,name=cfg.safe_name(name),mode=mode,concept=concept,description=description,
        resolution=cfg.numeric(resolution,32,None,'Reference resolution',True),pool=cfg.numeric(pool,2,None,'Pooling grid',True),
        latent_frames=cfg.numeric(latent_frames,1,None,'Latent frames',True),refinement=cfg.numeric(refinement,0,None,'Refinement steps',True),
        max_tokens=cfg.numeric(max_tokens,0,None,'Token budget',True),max_frames=cfg.numeric(max_frames,1,None,'Input frames',True),
        audio_seconds=cfg.numeric(audio_seconds,.025,None,'Audio seconds'),audio_concept=audio_concept,layout=layout)
    runtime.start(token,req)
    return 'Creating RefMod…',[],''

@guarded
def generate(token,prompt,selected,strength,retention,aspect,mp,duration,seed,preset,steps,upscale,upmp,refinesteps,first,last,batch,lora1='',weight1=1,lora2='',weight2=1,model='Use Settings',packs=None,drive_audio=None,audio_start=0,quick=False):
    if not prompt.strip():raise ValueError('Describe the scene, motion, and sound.')
    packs=list(packs or [])
    for filename in packs:
        refpacks.pack_path(filename)
    chosen_preset=preset
    preset=pika_profile.resolve(preset,drive_audio or packs or (selected if float(strength)>0 else []))
    w,h=cfg.canvas(aspect,mp);uw,uh=cfg.canvas(aspect,upmp)
    if quick:
        w,h,uw,uh=(max(64,round(n/64)*32) for n in (w,h,uw,uh))
    frames=cfg.frames_for(duration)
    if upscale and uw*uh<=w*h:raise ValueError('Upscale megapixels must be larger than the working canvas.')
    paths=[str(cfg.library_path(n)) for n in selected or []]
    strength=cfg.numeric(strength,0,1,'Reference strength');retention=cfg.numeric(retention,0,1,'Retention')
    profile=video_profile.settings()
    if (pika_profile.enabled(preset) or preset==turbo_draft.PRESET or preset in cfg.FUSION_PRESETS) and model=='Use Settings':
        profile=dict(profile,active=video_profile.INT8)
    if model!='Use Settings':
        if model not in (video_profile.INT8,video_profile.HYBRID):raise ValueError('Choose a video model.')
        profile=dict(profile,active=model)
    hybrid=profile['active']==video_profile.HYBRID
    if hybrid:
        video_profile.linked_path(profile)
    adapter,nsteps,_,_=cfg.sampling_settings(preset,steps)
    req=dict(kind='generate',video_profile=profile,prompt=prompt,mods=paths,strengths=[strength]*len(paths),retention=retention,width=w,height=h,frames=frames,
        seed=cfg.seed_value(seed),preset=preset,steps=nsteps,upscale=bool(upscale),output_frames=max(1,round(float(duration)*24)),
        up_width=uw,up_height=uh,refine_steps=cfg.numeric(refinesteps,1,8,'Refinement steps',True),first_frame=first,last_frame=last,
        batch=cfg.numeric(batch,1,None,'Batch count',True))
    req['refpacks']=packs
    if drive_audio:
        req['audio']=drive_audio
        req['audio_start']=cfg.numeric(audio_start,0,None,'Audio start')
    req['quick_version']=bool(quick)
    req['loras']=video_loras.selection([(lora1,weight1),(lora2,weight2)])
    if preset==turbo_draft.PRESET:
        turbo_draft.validate(req)
    else:
        pika_profile.validate(req)
        base_key=pika_profile.model_key(preset)
        cfg.require_models(([] if hybrid else [base_key])+['encoder','video_vae','audio_vae']+([adapter] if adapter else [])+(['upscaler','dmd','refiner'] if upscale else []))
    controls=dict(refpacks=packs,prompt=prompt,selected=selected or [],aspect=aspect,mp=mp,duration=duration,seed_input=cfg.seed_input(seed),preset=chosen_preset,custom_steps=steps,upscale=upscale,
                  strength=strength,upmp=upmp,model=model,loras=[(lora1,weight1),(lora2,weight2)])
    req['form']=controls
    runtime.start(token,req,controls)
    return (f'Quick version submitted at {w} × {h}. Full-size settings retained.' if quick else 'Video submitted. See Generation queue.'),gr.skip(),gr.skip()

def pack_menu(selected):
    names=refpacks.choices()
    return gr.update(choices=names,value=[n for n in selected or [] if n in names])

@guarded
def create_pack(token,media,name,kind,role,seconds):
    if not media:
        raise ValueError('Add reference media first.')
    if kind!='Photos' and len(media)!=1:
        raise ValueError('Select a single file for this media type.')
    if kind=='Audio':
        role='audio'
    if kind=='Video':
        role='motion' if role not in ('video','motion','reference') else role
    runtime.start(token,dict(kind='refpack',media=media,name=cfg.safe_name(name),pack_kind=kind,
                             role=role,seconds=cfg.numeric(seconds,0.25,60,'Clip seconds')))
    return 'Preparing RefPack…',[],''

@guarded
def save_pack_scene(token,names,name):
    if not names:
        raise ValueError('Select RefPacks to save together.')
    for filename in names:
        refpacks.pack_path(filename)
    runtime.start(token,dict(kind='refpack_scene',refpacks=names,name=cfg.safe_name(name)))
    return 'Saving RefPack scene…',[],''

def refresh_library(selected):
    return reference_selection(selected)


@guarded
def manage_refmods(names,confirmed,selected,remote):
    if remote:raise ValueError('Delete RefMods from the PC interface.')
    if not confirmed:raise ValueError('Confirm that the selected RefMods should move to the Windows Recycle Bin.')
    removed,errors=runtime.delete_refmods(names)
    available=library()
    message=f'Moved {len(removed)} RefMod(s) to the Windows Recycle Bin. Restore them there if needed.' if removed else 'No RefMods were moved.'
    if errors:message+='\n\nCould not move:\n\n'+'\n\n'.join(errors)
    return (gr.update(choices=available,value=[name for name in names or [] if name in available]),
            reference_selection([name for name in selected or [] if name not in removed]),False,message)


def lora_menus(first,second):
    choices=video_loras.choices()
    available={value for _,value in choices}
    return [gr.update(choices=choices,value=value if value in available else '') for value in (first,second)]

@guarded
def link_lora(location,first,second,remote):
    if remote:
        raise ValueError('Link local files from the PC interface.')
    path=video_loras.link(location or '')
    if path not in (first,second):
        if not first: first=path
        elif not second: second=path
    return *lora_menus(first,second),f'Linked {Path(path).name}.'

def describe_imports(files):
    from safetensors import safe_open
    rows=[]
    for file in files or []:
        try:
            with safe_open(str(file),framework='numpy') as f:
                data=f.metadata() or {}
                meta=json.loads(data.get('refmod_meta') or data['audio_refmod_meta'])
                kind=meta.get('kind') or ('audio' if 'audio_refmod_meta' in data else 'image')
                rows.append(f"{Path(file).name}: {kind} · {meta.get('name') or 'Unnamed reference'}")
        except Exception:
            rows.append(f'{Path(file).name}: could not read RefMod metadata.')
    return gr.update(value='\n'.join(rows),visible=bool(rows))

@guarded
def import_mod(files):
    if runtime.is_busy():raise ValueError('Wait for the active job before importing RefMods.')
    from safetensors import safe_open
    count=0
    for file in files or []:
        with safe_open(str(file),framework='numpy') as f:
            data=f.metadata() or {}
            if 'refmod_meta' not in data and 'audio_refmod_meta' not in data:raise ValueError(Path(file).name+' is not a RefMod file.')
        target=cfg.LIBRARY/Path(file).name
        if target.exists():target=cfg.LIBRARY/(target.stem+'_'+uuid.uuid4().hex[:8]+target.suffix)
        shutil.copy2(file,target);count+=1
    return f'Imported {count} RefMods. Refresh the library to select them.'

@guarded
def maintenance(token,action,profile,remote):
    if remote:raise ValueError('Manage model files from the local PC interface.')
    if profile not in MODEL_SETS:
        raise ValueError('Choose a model set.')
    keys=list(MODEL_SETS[profile][2])
    video=video_profile.settings()
    use_hybrid=video['active']==video_profile.HYBRID and profile=='Creator + video + upscale — 47.6 GB'
    if use_hybrid:
        video_profile.linked_path(video)
        keys.remove('base')
    runtime.start(token,dict(kind=action,keys=keys,verify_hybrid=video['path'] if use_hybrid else None))
    return 'Model operation started. Progress appears above.'

@guarded
def start_model_link(token,location,family,remote,pick):
    if remote:
        raise ValueError('Change model settings on the local PC.')
    if pick:
        location=browse_models(remote,family)
        if not isinstance(location,str):return gr.skip(),gr.skip(),gr.skip()
    location=str(cfg.existing_model_location(location))
    job=runtime.start(token,dict(kind='link',family=family,folder=location))
    return location, f'Checking {location}. Large checkpoints can take several minutes to verify.',job

def link_progress(token,job):
    if not job:return [gr.skip()]*4
    path=cfg.JOBS/job/'status.json'
    state=json.loads(path.read_text(encoding='utf-8'))
    if state['token']!=token or state['status'] in ('queued','running'):return [gr.skip()]*4
    return state['stage'],'',video_profile.active_label(),model_table()

@guarded
def browse_models(remote,kind):
    if remote:
        raise ValueError('Browse for model folders on the local PC.')
    import subprocess,sys
    dialogs={
        'lora':'filedialog.askopenfilename(parent=root,title="Choose a MiniMax H3 LoRA",filetypes=[("LoRA weights","*.safetensors")])',
        'grizzly':'filedialog.askdirectory(parent=root,title="Select GrizzlyMax models folder")',
        'standard':'filedialog.askdirectory(parent=root,title="Select existing MiniMax models folder")',
    }
    dialog=dialogs[kind]
    picker=('import tkinter as tk; from tkinter import filedialog; '
            'root=tk.Tk(); root.withdraw(); root.attributes("-topmost",True); '
            f'print({dialog}); root.destroy()')
    picked=subprocess.run([sys.executable,'-X','utf8','-c',picker],capture_output=True,text=True,
                          encoding='utf-8',check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    return picked.stdout.strip() or gr.skip()

def download_panel(state):
    if not state or state['kind']!='download':
        return ''
    transfer=state.get('transfer')
    if not transfer:
        return html.escape(state['stage'])
    done,total,speed=transfer['received'],transfer['total'],transfer['speed']
    if speed:
        minutes,seconds=divmod(round(max(0,total-done)/speed),60)
        eta=f'{minutes}m {seconds:02d}s'
    else:
        eta='estimating'
    name=html.escape(transfer['name'])
    return (f'<div><strong>{name}</strong><br><progress style="width:100%" value="{done}" max="{total}" aria-label="Model download"></progress>'
            f'<div>{done/1e9:.2f} / {total/1e9:.2f} GB ({100*done/total:.1f}%) · '
            f'{speed/1e6:.1f} MB/s · ETA {eta}</div></div>')

@guarded
def resume_connection(token,remote):
    if remote:
        raise ValueError('Manage model downloads from the local PC interface.')
    gr.Info(runtime.reconnect(token))

def queue_view(token,previous):
    rows=runtime.generation_list(token)
    live=[];recent=[]
    for row in rows:
        title=html.escape(row['label'])
        label=row['status'].capitalize()
        if row['position']:
            label=f"Waiting #{row['position']}"
        links=[]
        for i,file in enumerate(row.get('result',{}).get('files',[]),1):
            if not Path(file).is_file():continue
            href='./gradio_api/file='+quote(Path(file).as_posix(),safe='/:')
            links.append(f'<a href="{href}" target="_blank" rel="noopener">Open video {i}</a>')
        info=html.escape(row['stage']) if row['status']=='error' else ''
        button=(f'<button type="button" data-remove="{row["id"]}" aria-label="Remove {title} from queue">Remove</button>' if row['position'] else '')
        section=live if row['status'] in ('queued','running') else recent
        if section is recent:
            button=f'<button type="button" class="queue-rerun" data-rerun="{row["id"]}" aria-label="Run again: {title}">Run again</button>'
        section.append(f'<li><strong>{label}</strong><span>{title}</span>{button} {" ".join(links)} {info}</li>')
    panel=('<ul>'+''.join(live)+'</ul>' if live else '<p>Queue is empty.</p>')
    if recent:panel+='<details><summary>Recent submissions</summary><ul>'+''.join(recent)+'</ul></details>'
    return (panel,panel) if panel!=previous else (gr.skip(),gr.skip())

def queue_action(token,event:gr.EventData):
    try:
        if event.action=='rerun':
            _,created=runtime.run_again(token,event.job)
            gr.Info('Submitted again with the saved prompt, seed and settings.' if created else 'This retry is already running or waiting.')
        elif event.action=='remove':
            gr.Info(runtime.cancel_waiting(token,event.job))
        else:
            raise ValueError('Choose Run again or Remove.')
    except (OSError,ValueError) as e:gr.Warning(str(e))
    return queue_view(token,None)

@guarded
def inspect_project(token,key):
    return gr.update(visible=True),project_history.details(project_history.project(token,key)),key

@guarded
def reuse_project(token,key):
    p=project_history.project(token,key)
    for filename in p['req'].get('refpacks',[]):
        refpacks.pack_path(filename)
    choices=library(); adapters=video_loras.choices()
    v=project_history.reuse_values(p,choices,{path for _,path in adapters})
    if v['preset'] in cfg.FUSION_PRESETS:
        cfg.require_models([v['preset']])
    slots=[value for path,weight in v['slots'] for value in (gr.update(choices=adapters,value=path),weight)]
    with runtime.LOCK:
        saved=runtime.load_workspace(token)
        saved['controls']=dict(refpacks=p['req'].get('refpacks',[]),prompt=v['prompt'],selected=v['selected'],strength=v['strength'],retention=v['retention'],
                               aspect=v['aspect'],mp=v['mp'],duration=v['duration'],seed_input=v['seed'],preset=v['preset'],
                               custom_steps=v['steps'],upscale=v['upscale'],upmp=v['upmp'],model=v['model'],loras=v['slots'])
        saved['reused_generation']=dict(first_frame=v['frames'][0],last_frame=v['frames'][1],retention=v['retention'],
                                       refine_steps=v['refinesteps'],batch=v['batch'],audio=p['req'].get('audio'),
                                       audio_start=p['req'].get('audio_start',0))
        runtime.save_workspace(token,saved)
    gr.Info('Prompt, references and generation settings restored. Review them, then click Generate Video.')
    return (v['prompt'],reference_selection(v['selected']),v['strength'],v['retention'],v['aspect'],v['mp'],v['duration'],
            v['seed'],v['preset'],v['steps'],v['upscale'],v['upmp'],v['refinesteps'],
            *v['frames'],v['batch'],*slots,v['model'],pack_menu(p['req'].get('refpacks',[])),
            p['req'].get('audio') or None,p['req'].get('audio_start',0))

def media_url(path):
    return './gradio_api/file='+quote(Path(path).as_posix(),safe='/:')

@lru_cache(maxsize=4096)
def clip_poster(video,job_dir,index):
    import av
    poster=job_dir/f'gallery-{index}.jpg'
    if poster.is_file():return media_url(poster)
    try:
        with av.open(video) as media:
            frame=next(media.decode(video=0)).to_image()
        frame.thumbnail((192,192))
        temporary=poster.with_name(f'gallery-{uuid.uuid4().hex}.tmp')
        frame.convert('RGB').save(temporary,format='JPEG',quality=83)
        os.replace(temporary,poster)
        return media_url(poster)
    except (OSError,ValueError,StopIteration):
        return ''

def capture_clip_frame(token, end_frame, retention, refine_steps, batch, event:gr.EventData):
    import av

    source = runtime.workspace_clip_path(token, getattr(event,'key',''))
    seconds = cfg.numeric(getattr(event,'seconds',None),0,None,'Playback position')
    with av.open(str(source)) as media:
        stream = media.streams.video[0]
        offset = round(seconds / stream.time_base)
        if stream.duration is not None:
            offset = min(offset,max(0,stream.duration-1))
        timestamp = (stream.start_time or 0) + offset
        media.seek(timestamp,stream=stream,backward=True)
        selected = None
        for frame in media.decode(stream):
            if frame.pts is not None and frame.pts > timestamp:
                selected = selected or frame
                break
            selected = frame
        if selected is None:
            raise ValueError('No frame was available at that position.')
        image = selected.to_image()

    captures = runtime.workspace(token) / 'captured-frames'
    captures.mkdir(exist_ok=True)
    target = captures / f'captured-{uuid.uuid4().hex[:12]}.png'
    with target.open('xb') as file:
        image.save(file,format='PNG')
    with runtime.LOCK:
        saved = runtime.load_workspace(token)
        saved.setdefault('reused_generation',{}).update(
            first_frame=str(target),last_frame=end_frame,retention=retention,refine_steps=refine_steps,batch=batch)
        runtime.save_workspace(token,saved)
    gr.Info('Captured frame added as the first frame.')
    return str(target),gr.update(open=True)


CAPTURE_PLAYER_JS = """
const video = element.querySelector('video');
const button = element.querySelector('.capture-frame');
let presented = null;
const sync = () => {
    button.disabled = !video.dataset.key || !video.paused || video.seeking || video.readyState < 2;
};
for (const name of ['play','pause','loadeddata','seeked','ended']) video.addEventListener(name,sync);
for (const name of ['loadstart','emptied','seeking']) video.addEventListener(name,() => {
    presented = null;
    sync();
});
if (video.requestVideoFrameCallback) {
    const remember = (_, frame) => {
        presented = {source:video.currentSrc,seconds:frame.mediaTime};
        video.requestVideoFrameCallback(remember);
    };
    video.requestVideoFrameCallback(remember);
}
button.addEventListener('click',() => {
    sync();
    const seconds = presented?.source === video.currentSrc ? presented.seconds : video.currentTime;
    if (!button.disabled) trigger('click',{key:video.dataset.key,seconds});
});
sync();
"""


def clip_gallery(token,previous,pinned=''):
    clips=[]
    for clip in runtime.workspace_clips(token):
        job,index,_,file=clip
        if Path(file).is_file():clips.append(clip)
    destination='bin' if cfg.read_settings()['recycle_videos'] is True else 'folder'
    favorites=set(runtime.load_workspace(token).get('favorite_clips',[])) if token else set()
    lineup=runtime.load_workspace(token).get('shot_lineup',[]) if token else []
    keys=[destination,[(job,index,f'{job}-{index}' in favorites) for job,index,_,_ in clips],lineup]
    if keys==previous:return gr.skip(),gr.skip()
    buttons=[]
    for job,index,label,file in clips:
        title=html.escape(f'{label} · Clip {index}',quote=True)
        src=html.escape(media_url(file),quote=True)
        poster=html.escape(clip_poster(file,cfg.JOBS/job,index),quote=True)
        picture=f'<img loading="lazy" src="{poster}" alt="">' if poster else '▶'
        favorite=f'{job}-{index}' in favorites
        favorite_label=('Remove favorite: ' if favorite else 'Favorite: ')+title
        key=f'{job}-{index}';position=lineup.index(key)+1 if key in lineup else 0
        buttons.append(f'<span class="clip-item" hidden><button type="button" class="clip-tile" data-destination="{destination}" data-key="{key}" data-lineup="{position}" data-favorite="{str(favorite).lower()}" data-src="{src}" title="{title}" aria-label="Play {title}">{picture}</button><button type="button" class="clip-favorite" aria-label="{favorite_label}" aria-pressed="{str(favorite).lower()}" title="{favorite_label}">{"★" if favorite else "☆"}</button><button type="button" class="clip-remove" aria-label="Delete {title}" title="Delete video">×</button><label class="clip-select" title="Add or remove shot from lineup"><input type="checkbox" aria-label="Include {title} in lineup" {"checked" if position else ""}><span>{position or "Select"}</span></label></span>')
    return '<div class="clip-grid">'+''.join(buttons)+'</div><p class="clip-empty" hidden>No favorite videos yet. Use ☆ on an output to add it here.</p>',keys

def gallery_action(token,event:gr.EventData):
    try:
        if getattr(event,'action',None)=='favorite':
            runtime.favorite_clip(token,event.key,getattr(event,'favorite',None))
        elif getattr(event,'action',None) in ('lineup-add','lineup-remove'):
            runtime.edit_lineup(token,event.action.removeprefix('lineup-'),event.key)
        else:
            gr.Info(runtime.delete_clip(token,event.key,getattr(event,'destination',None)))
    except (OSError,ValueError) as exc:
        gr.Warning(f'Could not update the clip: {exc}')
    return clip_gallery(token,None,getattr(event,'pinned',''))

def lineup_view(token,previous):
    if not token:return gr.skip(),gr.skip()
    saved=runtime.load_workspace(token)
    keys=saved.get('shot_lineup',[])
    clips={f'{job}-{index}':(job,index,label,Path(file)) for job,index,label,file in runtime.workspace_clips(token)}
    available={key for key,(_,_,_,file) in clips.items() if file.is_file()}
    marker=[keys,sorted(available),bool(saved.get('latest_stitch'))]
    if marker==previous:return gr.skip(),gr.skip()
    rows=[];missing=False
    for position,key in enumerate(keys):
        clip=clips.get(key) if key in available else None
        title=html.escape(f'{clip[2]} · Clip {clip[1]}' if clip else 'Unavailable shot')
        poster=clip_poster(clip[3],cfg.JOBS/clip[0],clip[1]) if clip else ''
        picture=f'<img src="{html.escape(poster,quote=True)}" alt="">' if poster else ''
        missing=missing or not clip
        rows.append(f'<li data-key="{html.escape(key,quote=True)}">{picture}<span>{position+1}. {title}</span><div class="lineup-row-actions"><button type="button" data-action="move" data-direction="-1" aria-label="Move shot {position+1} up" {"disabled" if position==0 else ""}>↑</button><button type="button" data-action="move" data-direction="1" aria-label="Move shot {position+1} down" {"disabled" if position==len(keys)-1 else ""}>↓</button><button type="button" data-action="remove" aria-label="Remove shot {position+1} from lineup">Remove</button></div></li>')
    content='<ol>'+''.join(rows)+'</ol>' if rows else '<p>Select shots using the checkboxes on their thumbnails, or add the active video.</p>'
    if missing:content+='<p>Remove unavailable shots before playing or stitching.</p>'
    content+=f'<div class="lineup-actions"><button type="button" data-play-lineup {"disabled" if not keys or missing else ""}>Play lineup</button><button type="button" data-stop-lineup disabled>Stop lineup</button><button type="button" data-action="clear" {"disabled" if not keys and not saved.get("latest_stitch") else ""}>Clear lineup &amp; preview</button><span class="lineup-play-status" aria-live="polite"></span></div>'
    return content,marker


def lineup_action(token,event:gr.EventData):
    preview=gr.skip()
    try:
        runtime.edit_lineup(token,event.action,getattr(event,'key',None),getattr(event,'direction',None))
        if event.action=='clear':preview=''
    except (ValueError,OSError) as exc:gr.Warning(str(exc))
    return *lineup_view(token,None),preview


def clear_stitched_preview(token):
    runtime.edit_lineup(token,'dismiss-stitch')
    return '',*lineup_view(token,None)


def stitched_result(token):
    if not token:return ''
    saved=runtime.load_workspace(token).get('latest_stitch')
    if not saved:return ''
    path=Path(saved['path']);folder=(cfg.OUTPUTS/'Stitched videos').resolve()
    if path.resolve().parent!=folder or not path.is_file():return ''
    address=html.escape(media_url(path),quote=True)
    return f'<p>{saved["shots"]} shots · {saved["seconds"]:.1f} seconds</p><video controls playsinline preload="metadata" src="{address}" aria-label="Stitched lineup preview"></video><p><a href="{address}" download="{html.escape(path.name,quote=True)}">Download stitched MP4</a></p><button type="button" class="clear-stitched">Clear stitched preview</button>'


def stitch_lineup(token,progress=gr.Progress()):
    import av,shot_lineup
    try:
        keys,sources=runtime.lineup_sources(token)
        path,details=shot_lineup.stitch(sources,cfg.OUTPUTS/'Stitched videos',keys,lambda f,msg:progress(f,desc=msg))
        with runtime.LOCK:
            saved=runtime.load_workspace(token)
            saved['latest_stitch']=dict(path=str(path),shots=len(keys),seconds=details['duration_seconds'])
            runtime.save_workspace(token,saved)
        return stitched_result(token)
    except (OSError,ValueError,av.error.FFmpegError) as exc:raise gr.Error(f'Could not stitch the lineup: {exc}') from exc


def convert_to_gif(token,key,caption='',font='Arial'):
    import gif_export
    try:
        path=gif_export.export(runtime.workspace_clip_path(token,key),loop=True,caption=caption,font=font)
    except (OSError,ValueError,IndexError) as exc:
        raise gr.Error(f'GIF export failed: {exc}') from exc
    url=html.escape(media_url(path),quote=True)
    name=html.escape(path.name,quote=True)
    return f'<a href="{url}" download="{name}">Download GIF</a> · {name}<details><summary>Preview GIF</summary><img src="{url}" alt="Exported animated GIF" style="max-width:100%"></details>'

def generation_progress(token,previous):
    state,estimate=runtime.generation_estimate(token)
    content=''
    if state and state['kind']=='generate':
        status=state['status']
        stage=html.escape(state['stage'])
        batch=state.get('batch_total',1)
        clip=state.get('clip_index',len(state.get('result',{}).get('files',[]))+1)
        title=f'Video {min(clip,batch)} of {batch}' if batch>1 else 'Video generation'
        value=''
        detail=''
        progress=state.get('progress')
        if status=='complete':
            value=' value="100"'
            detail='100% complete'
        elif status=='running':
            percent=estimate['percent'] if estimate else 0
            value=f' value="{percent:g}"'
            remaining=estimate['remaining'] if estimate else None
            left='Estimating time left…' if remaining is None else f'About {generation_eta.duration(remaining)} left'
            detail=f'{percent:.0f}% overall · {left}'
        if status in ('running','complete'):
            elapsed=estimate['elapsed'] if estimate else (state.get('finished') or time.time())-state['started']
            detail+=f' · Elapsed {project_history.clock(elapsed)}'
        if status=='running' and progress and progress[1]>0:
            detail+=f' · Stage {progress[0]:g} / {progress[1]:g}'
        if status in ('running','complete'):
            bar=f'<progress max="100"{value} aria-label="Video generation progress"></progress>'
        else:
            bar=''
        content=f'<div class="generation-progress"><strong>{title}</strong><div>{stage}</div>{bar}<span>{detail}</span></div>'
    if content==previous:return gr.skip(),gr.skip()
    return gr.update(value=content,visible=bool(content)),content

def poll(token,last_seen):
    if not token:return [gr.skip()]*10
    state=runtime.current(token);busy=runtime.is_busy()
    create_btn=gr.update(interactive=not busy,value='Working…' if busy else 'Create RefMod')
    generate_btn=gr.update(interactive=True,value='Add to queue' if busy else 'Generate Video')
    transfer_ui=[download_panel(state),gr.update(interactive=bool(state and state.get('transfer') and not state.get('cancelled')))]
    if not state:return ['Ready. Add references or open Settings to set up models.',create_btn,generate_btn,*([gr.skip()]*5),*transfer_ui]
    elapsed=(state.get('finished') or time.time())-state['started']
    progress=state.get('progress');step=f' · {progress[0]}/{progress[1]}' if progress else ''
    dot='<span class="live-dot"></span>' if state['status']=='running' else ''
    status=f"{dot}<strong>{html.escape(state['stage'])}</strong>{step} · {elapsed:.0f}s"
    r=state['result']
    files=[file for file in r.get('files',[]) if Path(file).is_file()]
    marker=state['id']+state['status']+str(len(files))
    if marker==last_seen or state['status'] in ('running','queued'):return [status,create_btn,generate_btn,*([gr.skip()]*5),*transfer_ui]
    log=Path(state['job_dir'])/'worker.log'
    return [status,create_btn,generate_btn,files,r.get('details',''),str(log) if log.is_file() else None,marker,model_table(),*transfer_ui]

def restore(token):
    saved=runtime.load_workspace(token);c=saved.get('controls',{})
    if not saved.get('pika_default_0111'):
        if not saved.get('reused_generation'):
            saved['controls_before_pika_default']=dict(c)
            c=dict(c,model='Use Settings',preset=c.get('preset') if pika_profile.enabled(c.get('preset')) else cfg.DEFAULT_PRESET)
            saved['controls']=c
        saved['pika_default_0111']=True
        runtime.save_workspace(token,saved)
    request={}
    job=saved.get('job','')
    if job and Path(job).name==job:
        request_path=cfg.JOBS/job/'request.json'
        if request_path.is_file():request=json.loads(request_path.read_text(encoding='utf-8'))
    creator=request if request.get('kind')=='create' else {}
    frames=saved.get('reused_generation') or (request if request.get('kind')=='generate' else {})
    media=[p for p in creator.get('media',[]) if Path(p).is_file()]
    slots=c.get('loras',[('',1),('',1)])
    menus=lora_menus(slots[0][0],slots[1][0])
    preset=cfg.saved_preset(c)
    if preset in cfg.FUSION_PRESETS and preset not in installed_fusion():
        preset=cfg.DEFAULT_PRESET
    # Older workspaces stored the generated number, so only restore an explicit input.
    return (token,c.get('prompt',''),reference_selection(c.get('selected',[])),c.get('aspect','Portrait 9:16'),
            c.get('mp',.6),c.get('duration',5),c.get('seed_input',''),preset,c.get('upscale',False),media or None,creator.get('audio'),creator.get('name',''),
            creator.get('mode','Full Reference'),creator.get('concept','identity'),creator.get('description',''),frames.get('first_frame'),frames.get('last_frame'),
            menus[0],slots[0][1],menus[1],slots[1][1],c.get('custom_steps',20),
            c.get('model','Use Settings'),c.get('strength',1),frames.get('retention',1),c.get('upmp',1.2),frames.get('refine_steps',2),frames.get('batch',1),pack_menu(c.get('refpacks',[])),
            frames.get('audio') or None,frames.get('audio_start',0))

def save_network(enabled,username,password):
    if runtime.is_busy():raise gr.Error('Finish or stop the active job first.')
    if password and not username.strip():raise gr.Error('Enter a username when using a password.')
    cfg.update_settings(phone_enabled=enabled,username=username.strip(),password=password)
    return 'Saved. Restart with RUN.bat to apply phone access settings.'

def check_app_update(remote=False):
    if remote:raise gr.Error('Update the app from this PC.')
    try:
        manifest,available=app_updates.check()
        return f"Installed {cfg.VERSION}. Latest release {manifest['version']}." + (' Click Update app to install it.' if available else ' You are up to date.')
    except Exception as error:
        raise gr.Error(str(error)) from error

def update_app(remote=False,progress=gr.Progress()):
    if remote:raise gr.Error('Update the app from this PC.')
    try:
        with runtime.LOCK:
            if runtime.is_busy() or runtime.PENDING:
                raise ValueError('Finish or stop the active job and clear the waiting queue before updating.')
        progress(0,desc='Downloading and verifying the update')
        folder=app_updates.prepare()
        if folder is None:return 'You are up to date.'
        with runtime.LOCK:
            if runtime.is_busy() or runtime.PENDING:
                raise ValueError('A job started while the update downloaded. Finish it, then click Update app again.')
            runtime.SHUTTING_DOWN=True
            try:
                app_updates.launch_prepared(folder,wait_pid=os.getpid(),relaunch=True)
            except Exception:
                runtime.SHUTTING_DOWN=False
                raise
        def close_for_update():
            time.sleep(2)
            for server in SERVERS:server.close()
            os._exit(0)
        threading.Thread(target=close_for_update,daemon=True).start()
        return 'The verified update is ready. RefMod will close, install it and restart. Refresh this page when it returns.'
    except Exception as error:
        raise gr.Error(str(error)) from error

def stop_server(confirmed):
    if not confirmed:raise gr.Error('Confirm that restarting requires RUN.bat on the PC.')
    if runtime.is_busy():raise gr.Error('Finish or stop the active job first.')
    def end():
        time.sleep(1)
        for server in SERVERS:server.close()
        os._exit(0)
    threading.Thread(target=end,daemon=True).start()
    return 'Stopping both app interfaces. Restart with RUN.bat on the PC.'

@guarded
def send_to_facefix(token, key):
    if not key:
        raise ValueError('Select a generated video first.')
    path = runtime.workspace_clip_path(token, key)
    if not path.is_file():
        raise ValueError('This video is no longer available. Select another clip.')
    return str(path), gr.update(selected='facefix')


def start_facefix(token, key, upload):
    try:
        path = upload or runtime.workspace_clip_path(token, key)
        job = runtime.start(token, dict(kind='facefix', media=[str(path)]))
        return job, 'Starting FaceFix…', None
    except (OSError, ValueError, IndexError) as exc:
        raise gr.Error(str(exc)) from exc


def facefix_status(token, job):
    if not job:
        return gr.skip(), gr.skip(), gr.skip()
    state = runtime.current(token)
    if not state or state['id'] != job:
        state = json.loads((cfg.JOBS / job / 'status.json').read_text(encoding='utf-8'))
    if state['token'] != token:
        return gr.skip(), gr.skip(), ''
    result = state.get('result', {})
    finished = state['status'] not in ('running', 'queued')
    return result.get('details') or state['stage'], result.get('video') or gr.skip(), '' if finished else gr.skip()


@guarded
def render_first_frame(token, prompt, selected, packs, aspect, mp, seed,
                       lora1='', weight1=1, lora2='', weight2=1):
    if not prompt.strip():
        raise ValueError('Describe the opening image.')
    selected, packs = list(selected or []), list(packs or [])
    for name in packs:
        refpacks.pack_path(name)
    mods = [str(cfg.library_path(name)) for name in selected]
    preset = pika_profile.resolve('pika_auto', mods or packs)
    adapter, steps, _, _ = cfg.sampling_settings(preset, 6)
    cfg.require_models([pika_profile.model_key(preset), 'encoder', 'video_vae', 'audio_vae', adapter])
    width, height = cfg.canvas(aspect, mp)
    # 22 frames is the largest H3 sampling-grid length below one second.
    request = dict(kind='first_frame', prompt=prompt, mods=mods, strengths=[1.0]*len(mods),
                   refpacks=packs, video_profile={'active':video_profile.INT8}, preset=preset,
                   steps=steps, retention=1.0, width=width, height=height, frames=22,
                   seed=cfg.seed_value(seed), upscale=False, still_aspect=aspect, still_mp=mp,
                   loras=video_loras.selection([(lora1,weight1),(lora2,weight2)]))
    job = runtime.start(token, request)
    return job, 'Starting first-frame render…', None, gr.update(interactive=False)


def first_frame_receipt(token, job):
    if not token or not re.fullmatch(r'[0-9]{8}-[0-9]{6}-[a-f0-9]{8}', job or ''):
        return None, None
    folder = cfg.JOBS / job
    receipt = folder / 'status.json'
    if not receipt.is_file():
        return None, None
    state = json.loads(receipt.read_text(encoding='utf-8'))
    if state['token'] != token or state['kind'] != 'first_frame':
        return None, None
    image = folder / 'first-frame.png'
    if state['status'] == 'complete' and state['result'].get('image') == str(image) and image.is_file():
        return state, image
    return state, None


def first_frame_status(token, job, previous):
    state, image = first_frame_receipt(token, job)
    if not state:
        return [gr.skip()]*4
    step = state.get('progress')
    message = state['stage']
    if state['status'] in ('running', 'queued') and (runtime.current(token) or {}).get('id') != job:
        message = 'The previous render stopped. Click Render First Frame to try again.'
    elif state['status'] == 'running' and step:
        message += f' · Step {step[0]}/{step[1]}'
    if image:
        message = state['result']['details']
    marker = (job, message, bool(image))
    if marker == previous:
        return [gr.skip()]*4
    return message, str(image) if image else None, gr.update(interactive=bool(image)), marker


@guarded
def send_first_frame(token, job, motion_prompt, preset, end_frame):
    _, image = first_frame_receipt(token, job)
    if image is None:
        raise ValueError('Render a first frame before sending it to Generate Video.')
    request = json.loads((image.parent / 'request.json').read_text(encoding='utf-8'))
    aspect, mp = request['still_aspect'], request['still_mp']
    with runtime.LOCK:
        saved = runtime.load_workspace(token)
        saved.setdefault('controls', {}).update(prompt=motion_prompt, preset=preset, aspect=aspect,
                                                mp=mp, selected=[], refpacks=[])
        saved.setdefault('reused_generation', {}).update(first_frame=str(image), last_frame=end_frame)
        runtime.save_workspace(token, saved)
    return str(image), [], [], aspect, mp, gr.update(selected='generate'), gr.update(open=True)


def lora_controls(remote, note):
    with gr.Accordion('LoRAs (optional)',open=False):
        gr.Markdown(note)
        slots = []
        choices = video_loras.choices()
        for index in (1,2):
            with gr.Row():
                slots.append(gr.Dropdown(choices,value='',label=f'LoRA {index}'))
                slots.append(gr.Number(value=1,label=f'LoRA {index} strength'))
        refresh = gr.Button('Refresh LoRA list')
        with gr.Group(visible=not remote):
            path = gr.Textbox(label='Local LoRA file')
            with gr.Row():
                browse = gr.Button('Browse for LoRA')
                link = gr.Button('Link LoRA')
            message = gr.Textbox(label='LoRA link status',interactive=False)
    return slots, refresh, path, browse, link, message


def bind_lora_controls(controls, remote):
    slots, refresh, path, browse, link, message = controls
    selectors = slots[::2]
    browse.click(lambda:browse_models(remote,'lora'),None,path)
    link.click(lambda loc,a,b:link_lora(loc,a,b,remote),[path,*selectors],
               [*selectors,message],concurrency_id='lora-links')
    refresh.click(lora_menus,selectors,selectors,queue=False)


def build_ui(remote=False):
    settings=cfg.read_settings();logo=base64.b64encode((cfg.APP/'assets/ggf-brain-logo.png').read_bytes()).decode()
    missing=any(m['status']=='Missing or incomplete' for m in displayed_models() if not cfg.FILES[m['model']].get('optional'))
    insert_reference_js=(cfg.APP/'assets/prompt-shortcuts.js').read_text(encoding='utf-8')
    with gr.Blocks(title='Minimax Refmod · Get Going Fast') as ui:
        token=gr.State('');last_seen=gr.State('');browser_token=gr.Textbox(visible=False)
        gr.HTML('<header class="ggf-hero"><div><div class="ggf-kicker">GET GOING FAST · LOCAL AI</div><h1>Minimax Refmod</h1><p>Create reusable references. Bring them into your next video.</p><nav class="ggf-links"><a href="https://getgoingfast.pro" target="_blank" rel="noopener">GetGoingFast.pro ↗</a><a href="https://youtube.com/@TheAIHobbyGuy" target="_blank" rel="noopener">TheAIHobbyGuy ↗</a></nav></div><div class="ggf-hero-slogan">Your Time Is Limited.<br><strong>Get Going Fast.</strong></div><img class="ggf-hero-logo" alt="Get Going Fast" src="data:image/png;base64,'+logo+'"></header>')
        activity=gr.HTML('Ready. Set up models in Settings to begin.',elem_id='activity')
        with gr.Tabs(selected='settings' if missing and not remote else 'create') as tabs:
            with gr.Tab('Create RefMod',id='create'):
                gr.Markdown('**1. Add references → 2. Name your RefMod → 3. Create.** Full Reference retains more detail. Compressed Reference reduces token cost and can lose identity detail.')
                with gr.Row():
                    with gr.Column():
                        media=gr.File(file_count='multiple',file_types=list(previews.PICTURES+previews.VIDEOS),label='Reference images and videos',type='filepath',elem_id='ref-media')
                        media_view=gr.HTML(elem_id='ref-media-preview')
                        audio=gr.File(type='filepath',label='Optional audio reference',file_types=list(previews.AUDIO),elem_id='ref-audio')
                        audio_view=gr.HTML(elem_id='ref-audio-preview')
                    with gr.Column():
                        name=gr.Textbox(label='RefMod name',placeholder='e.g. red_jacket or character_alex')
                        mode=gr.Radio(['Full Reference','Compressed Reference'],value='Full Reference',label='Reference mode')
                        concept=gr.Dropdown([('Identity','identity'),('Clothing','clothing'),('Style','style'),('Pose or motion','pose_motion'),('Background','background'),('General reference','generic')],value='identity',filterable=False,label='Reference purpose')
                        description=gr.Textbox(label='Description',placeholder='What should this reference preserve?')
                        make=gr.Button('Create RefMod',variant='primary',elem_classes='main-action')
                        stop1=gr.Button('Stop')
                        gr.Markdown('Saved RefMods appear in the Generate Video library. A reference guides the result; it does not guarantee exact identity or motion.')
                with gr.Accordion('Creation settings',open=False):
                    with gr.Row():
                        resolution=gr.Number(value=1024,minimum=32,precision=0,label='Reference resolution')
                        max_frames=gr.Number(value=450,precision=0,label='Maximum input video frames')
                        latent_frames=gr.Number(value=56,precision=0,label='Video temporal limit',info='Full Reference: sampled source frames; use 22 or more to retain motion. Compressed Reference: maximum latent frames. Sampling covers the clip.')
                    with gr.Row():
                        pool=gr.Number(value=16,minimum=2,precision=0,step=2,label='Compressed pooling grid',visible=False)
                        refinement=gr.Number(value=500,minimum=0,precision=0,label='Compressed refinement steps',visible=False)
                        max_tokens=gr.Number(value=5120,precision=0,label='Token budget (0 = unlimited)')
                    with gr.Row():
                        audio_seconds=gr.Number(value=30,label='Audio reference seconds')
                        audio_concept=gr.Dropdown([('Voice','voice'),('Singing','singing'),('Music style','music_style'),('Sound effects','sound_fx'),('Ambience','ambience')],value='voice',filterable=False,label='Audio purpose')
                        layout=gr.Radio([('Separate files','separate_files'),('One bundle','bundle')],value='separate_files',label='Save format')
            with gr.Tab('Create RefPack',id='refpacks'):
                pack_kind=gr.Radio(['Photos','Video','Audio','Import'],value='Photos',label='Reference type')
                pack_media=gr.File(file_count='multiple',type='filepath',label='Reference files',file_types=list(dict.fromkeys(previews.PICTURES+previews.VIDEOS+previews.AUDIO+('.safetensors',))))
                pack_name=gr.Textbox(label='Pack name')
                pack_role=gr.Dropdown(list(refpacks.ROLES),value='character',label='Role')
                pack_seconds=gr.Number(value=5,minimum=0.25,maximum=60,visible=False,label='First seconds of video or audio to use')
                pack_create=gr.Button('Save RefPack')
                gr.Markdown('One photo is enough. Add more views of the same subject to the same pack. After saving, open Generate Video and select the pack.')
            with gr.Tab('Render First Frame',id='first_frame') as first_frame_tab:
                gr.Markdown('Pika Flex (6 steps) renders a sub-second clip and saves its first frame as a PNG. The image carries the visible references, so you can animate it without selecting those RefMods or RefPacks again.')
                with gr.Row():
                    with gr.Column():
                        still_folder=gr.Dropdown(reference_library.folders(),value='All',label='Reference folder',filterable=False)
                        still_refs=gr.Dropdown(library(),multiselect=True,value=[],label='RefMods')
                        still_packs=gr.Dropdown(refpacks.choices(),multiselect=True,value=[],label='RefPacks',
                                                info='Pack tags follow selection order, such as <Character 1>. When mixing, RefMod picture numbers follow the pack references.')
                        still_thumbnails=gr.HTML('')
                        still_labels=gr.Textbox(label='RefMod prompt labels',interactive=False,visible=False)
                        still_shortcuts=gr.HTML('',visible=False,elem_id='first-frame-prompt-shortcuts',
                                               elem_classes='ref-prompt-shortcuts',js_on_load=insert_reference_js)
                        still_prompt=gr.Textbox(label='Opening image prompt',elem_id='opening-image-prompt',lines=5,
                                               placeholder='Describe the characters, framing, and setting in the opening image.')
                        with gr.Row():
                            still_aspect=gr.Dropdown(['Portrait 9:16','Landscape 16:9','Square 1:1'],
                                                     value='Landscape 16:9',label='Aspect ratio',filterable=False)
                            still_mp=gr.Number(value=.35,label='Working megapixels')
                        still_seed=gr.Textbox(label='Seed',placeholder='Random if blank')
                        still_loras=lora_controls(
                            remote,'Choose MiniMax H3 LoRAs to shape the opening image. Set strength to 0 to skip an adapter.')
                        still_render=gr.Button('Render First Frame',variant='primary',elem_classes='main-action')
                    with gr.Column():
                        still_status=gr.Textbox(value='Ready to render.',label='First-frame status',interactive=False)
                        still_preview=gr.Image(label='Rendered first frame',interactive=False,type='filepath')
                        still_use=gr.Button('Use in Generate Video',interactive=False)
                still_job=gr.State('')
                still_marker=gr.State()
            with gr.Tab('Generate Video',id='generate') as gen_tab:
                gr.Markdown('**Select saved RefMods and describe the scene, movement, dialogue, and sound.** Use the reference labels below in your prompt. Ctrl+Enter starts the visible Create or Generate action.')
                with gr.Row(elem_id='generation-layout'):
                    with gr.Column(elem_id='generation-inputs'):
                        reference_folder=gr.Dropdown(reference_library.folders(),value='All',label='Reference folder',filterable=False,
                                                     info='Browse a folder; already selected references stay selected.')
                        selected=gr.Dropdown(library(),multiselect=True,label='RefMod library',info='Use ↑ / ↓ to change order; double-click a name to replace it. Every active member of a selected bundle is used, even when its tag is not in the prompt.',elem_id='refmod-library',value=[])
                        pack_selection=gr.Dropdown(refpacks.choices(),multiselect=True,value=[],label='RefPacks',info='Available across generation presets. Address packs in selection order, for example <Character 1> wears <Outfit 1>. RefMod picture numbers follow pack references.')
                        reference_thumbnails=gr.HTML('')
                        with gr.Accordion('Save selected RefPacks as a scene',open=False):
                            scene_name=gr.Textbox(label='Scene name')
                            save_scene=gr.Button('Save RefPack scene')
                        refresh_packs=gr.Button('Refresh RefPacks',size='sm')
                        refmod_sort=gr.HTML('',elem_id='refmod-order',
                            js_on_load=(cfg.APP/'assets/refmod-order.js').read_text(encoding='utf-8'))
                        replace_target=gr.State('')
                        with gr.Group(visible=False,elem_id='refmod-replace') as replace_panel:
                            replacement=gr.Dropdown(library(),label='Choose one replacement',value=None,filterable=True)
                            cancel_replace=gr.Button('Cancel replacement',size='sm')
                        refresh=gr.Button('Refresh library',size='sm')
                        labels=gr.Textbox(label='Reference labels for your prompt',interactive=False,lines=3)
                        shortcuts=gr.HTML('',visible=False,elem_id='prompt-shortcuts',
                                          elem_classes='ref-prompt-shortcuts',js_on_load=insert_reference_js)
                        prompt=gr.Textbox(label='Scene and sound',elem_id='scene-and-sound',lines=8,placeholder='The character from <Picture 1> walks through a rainy street. Gentle camera tracking. Footsteps and distant traffic.')
                        with gr.Row():
                            aspect=gr.Dropdown(['Portrait 9:16','Landscape 16:9','Square 1:1'],value='Portrait 9:16',filterable=False,label='Aspect ratio')
                        duration=gr.Number(value=5,label='Duration in seconds',info='Export length at 24 fps. Enter 1 for a one-second clip.')
                        installed=installed_fusion()
                        fusion_inventory=gr.State(installed)
                        with gr.HTML(html_template='<div>@children</div>',elem_id='generation-presets',
                                     js_on_load=(cfg.APP/'assets/preset-groups.js').read_text(encoding='utf-8'),
                                     groups={key:group for group,pairs in PRESET_GROUPS.items() for key,_ in pairs}):
                            preset=gr.Radio(preset_choices(installed),value=cfg.DEFAULT_PRESET,label='Generation preset')
                        with gr.Accordion('Drive video with audio',open=False):
                            gr.Markdown('Use a saved visual RefMod, a RefPack, or a portrait to perform to this recording.')
                            drive_audio=gr.File(type='filepath',file_types=list(previews.AUDIO),label='Song or dialogue')
                            drive_start=gr.Number(value=0,minimum=0,label='Start in recording (seconds)')
                        generation_loras=lora_controls(
                            remote,'Choose MiniMax H3 video LoRAs. Set strength to 0 to skip an adapter. Select Custom steps if you supply your own speed LoRA.')
                        slots=generation_loras[0]
                        go=gr.Button('Generate Video',variant='primary',elem_classes='main-action')
                        quick_go=gr.Button('Quick version · half resolution',elem_id='quick-version')
                        gr.Markdown('Same preset, half width and height (rounded to supported sizes). About one-quarter as many pixels; full-size settings stay unchanged.')
                        stop2=gr.Button('Stop current job')
                    with gr.Column(elem_id='generation-output'):
                        count_options=''.join(f'<option value="{i}"{" selected" if i==20 else ""}>{i}</option>' for i in range(1,21))+'<option value="all">All</option>'
                        generation_bar=gr.HTML('',visible=False,elem_id='generation-progress')
                        progress_marker=gr.State('')
                        clip_player=gr.HTML('<video controls playsinline preload="metadata" aria-label="Generated video"></video><div class="clip-caption" aria-live="polite">Completed videos appear here.</div>'
                                '<div class="clip-tools"><button type="button" class="capture-frame" disabled title="Pause or scrub the video to capture a frame">Capture Frame</button>'
                                f'<label><input type="checkbox" class="loop-playback"> Loop playback</label><label><input type="checkbox" class="continuous-playback"> Continuous play</label><label>Thumbnails shown <select aria-label="Thumbnails shown">{count_options}</select></label><label>Show <select aria-label="Filter outputs"><option value="all">All outputs</option><option value="favorites">Favorites</option></select></label><button type="button" class="favorite-current" aria-pressed="false" hidden>☆ Favorite</button><button type="button" class="lineup-current" hidden>Add to lineup</button><button type="button" class="delete-current" hidden>× Delete current video</button></div>',
                                elem_id='clip-player',js_on_load=CAPTURE_PLAYER_JS)
                        with gr.Row():
                            reuse_prompt=gr.Button('Reuse prompt & settings',size='sm',elem_id='reuse-active-prompt')
                            gif_button=gr.Button('Convert to GIF',size='sm',elem_id='convert-to-gif')
                            send_facefix=gr.Button('Send to FaceFix',size='sm',elem_id='send-to-facefix')
                        with gr.Accordion('GIF caption (optional)',open=False):
                            gif_caption=gr.Textbox(label='Caption',placeholder='Add a caption to the bottom of the GIF',lines=2)
                            gif_font=gr.Dropdown(['Arial','Times New Roman','Courier New'],value='Arial',filterable=False,label='Caption font')
                        gif_result=gr.HTML('')
                        gallery=gr.HTML('',elem_id='clip-gallery',js_on_load=(cfg.APP/'assets/clip-gallery.js').read_text(encoding='utf-8'))
                        gr.HTML('<div class="clip-navigation-bar"><button type="button" class="clips-prev" aria-label="Previous thumbnail page">Previous</button><span class="clip-page-status" aria-live="polite"></span><button type="button" class="clips-next" aria-label="Next thumbnail page">Next</button></div>',elem_id='clip-navigation')
                        gallery_keys=gr.State(None)
                        pinned_key=gr.Textbox(visible=False)
                        with gr.Group(elem_id='shot-lineup-box'):
                            gr.Markdown('### Shot lineup\nSelect shots, arrange them with the arrows, then play or stitch them in that order.')
                            lineup=gr.HTML('',elem_id='shot-lineup',js_on_load=(cfg.APP/'assets/shot-lineup.js').read_text(encoding='utf-8'))
                            lineup_marker=gr.State(None)
                            stitch_button=gr.Button('Stitch lineup into MP4',size='sm')
                            gr.Markdown('Stitching keeps the audio, uses the first shot’s canvas at 24 fps, and fits other shots without cropping.')
                            stitched=gr.HTML('',elem_id='stitched-output',js_on_load="""element.addEventListener('click',event=>{if(event.target.closest('.clear-stitched')){element.querySelector('video')?.pause();trigger('click',{});}});""")
                        with gr.Group(elem_id='queue-box'):
                            gr.Markdown('### Generation queue')
                            queue_panel=gr.HTML('<p>Queue is empty.</p>',elem_id='generation-queue',
                                js_on_load="""element.addEventListener('click',event=>{const button=event.target.closest('button[data-remove],button[data-rerun]');if(button)trigger('click',{job:button.dataset.rerun||button.dataset.remove,action:button.dataset.rerun?'rerun':'remove'});});""")
                            queue_marker=gr.State(None)
                        inspect=gr.Button('View project details',elem_id='inspect-project',size='sm')
                        gr.Markdown('Double-click a video or thumbnail to see how it was made.')
                        inspected_key=gr.State('')
                        with gr.Group(visible=False,elem_id='project-details') as project_panel:
                            facts=gr.HTML()
                            with gr.Row():
                                reuse=gr.Button('Reuse these settings',variant='primary')
                                dismiss=gr.Button('Close details')
                with gr.Accordion('Video settings',open=False) as video_settings:
                    run_model=gr.Dropdown(['Use Settings',video_profile.INT8,video_profile.HYBRID],value='Use Settings',label='Model for this generation',
                                          info='A project can reuse its original model without changing your default.')
                    with gr.Row():
                        mp=gr.Number(value=.5,label='Working megapixels')
                        seed=gr.Textbox(value='',label='Seed',placeholder='Random',info='Leave blank for a new seed each run. Enter a number to reuse it.')
                        steps=gr.Number(value=20,precision=0,minimum=1,label='Sampling steps',elem_id='generation-step-count')
                        batch=gr.Number(value=1,precision=0,minimum=1,label='Sequential videos')
                    with gr.Row():
                        strength=gr.Slider(0,1,value=1,step=.05,label='RefMod strength')
                        retention=gr.Slider(0,1,value=1,step=.05,label='Reference retention')
                    with gr.Row():
                        first=gr.Image(type='filepath',label='Optional first frame',height=160,elem_id='first-frame')
                        last=gr.Image(type='filepath',label='Optional last frame',height=160,elem_id='last-frame')
                    upscale=gr.Checkbox(False,label='Upscale and refine video',elem_classes='ggf-toggle')
                    with gr.Row(visible=False) as upscale_options:
                        upmp=gr.Number(value=1.2,label='Upscaled megapixels')
                        refinesteps=gr.Slider(1,8,value=2,step=1,label='Refinement steps')
                    gr.Markdown('Exports match the entered duration at 24 fps. Long clips and large canvases use more memory. Upscale uses a learned latent upscaler and preserves the generated audio.')
                with gr.Accordion('Import existing RefMods',open=False):
                    imports=gr.File(file_count='multiple',file_types=['.safetensors'],label='RefMod files',elem_id='ref-import')
                    import_view=gr.Textbox(label='Selected RefMods',interactive=False,visible=False)
                    import_button=gr.Button('Add to library');import_status=gr.Markdown()
            with gr.Tab('FaceFix',id='facefix'):
                gr.Markdown('Refine the largest tracked face in a shot using MiniMax H3. Upload an MP4 or select a clip in Generate Video. The result is a new MP4 with the original audio.')
                fix_input=gr.File(label='Optional MP4 (overrides gallery selection)', file_types=['.mp4'], type='filepath')
                fix_button=gr.Button('Fix faces in video')
                fix_job=gr.State('')
                fix_status=gr.Textbox(label='FaceFix status',interactive=False)
                fix_output=gr.File(label='Download refined MP4',interactive=False)
            with gr.Tab('Reference library',id='library') as library_tab:
                gr.Markdown('### Organize references\nLibrary folders group references without moving model files or breaking saved projects. Select references to see their source previews. Use Unfiled to remove a folder assignment.')
                organizer_kind=gr.Radio(['RefMods','RefPacks'],value='RefMods',label='Reference type')
                organizer_selected=gr.Dropdown(library(),multiselect=True,value=[],label='References to organize')
                organizer_preview=gr.HTML('')
                organizer_folder=gr.Textbox(label='Folder name',placeholder='e.g. Characters, Locations, Outfits')
                with gr.Row():
                    organizer_save=gr.Button('Assign folder',interactive=not remote)
                    organizer_refresh=gr.Button('Refresh references')
                    recover_previews=gr.Button('Recover existing thumbnails',interactive=not remote)
                organizer_status=gr.Markdown('New image and video references retain a small source thumbnail. Audio-only references show no image.')
                gr.Markdown('### Manage saved RefMods\nChoose one or more RefMods to remove. Files go to the Windows Recycle Bin, where they can be restored. RefMods used by running or queued generations are protected.',elem_id='refmod-manager-intro')
                manager_selected=gr.Dropdown(library(),multiselect=True,value=[],label='Saved RefMods',elem_id='refmod-manager',interactive=not remote)
                manager_refresh=gr.Button('Refresh RefMods')
                manager_confirm=gr.Checkbox(False,label='Move the selected RefMods to the Windows Recycle Bin',interactive=not remote)
                manager_delete=gr.Button('Delete selected RefMods',variant='stop',interactive=not remote)
                manager_status=gr.Markdown('Choose RefMods, confirm, then click Delete selected RefMods.',elem_id='refmod-manager-status')
                if remote:gr.Markdown('RefMod deletion is available on the PC interface.')
            if not remote:
                with gr.Tab('Admin', id='admin'):
                    gr.Markdown('### Turbo Fusion models')
                    fusion_choice=gr.Dropdown([(spec[0],key) for key,spec in cfg.FUSION_PRESETS.items()],
                                              value='fusion_4_lite',label='Adapter')
                    fusion_delete=gr.Checkbox(False,label='Permanently delete this local adapter on Remove',
                                              info='Leave unchecked to archive it. External linked files are always kept.')
                    fusion_availability=gr.Markdown(fusion_status_text('fusion_4_lite'))
                    with gr.Row():
                        fusion_add=gr.Button('Add model',variant='primary')
                        fusion_remove=gr.Button('Remove model')
                    gr.Markdown('Add downloads or restores the selected adapter and verifies its shared models. '
                                'Remove archives the local adapter on this PC or disconnects an external file.')
                    fusion_status=gr.Markdown()
            with gr.Tab('Settings',id='settings'):
                with gr.Group(visible=not remote):
                    gr.Markdown('### Worker recovery\nIf generation waits for a previous worker after a forced shutdown, clear orphaned workers here. Workers attached to a running app and queued jobs are protected; no files are deleted.')
                    with gr.Row():
                        inspect_workers=gr.Button('Check workers')
                        clear_workers=gr.Button('Clear orphaned workers')
                    worker_status=gr.Markdown()
                with gr.Group(visible=not remote):
                    gr.Markdown('### Output gallery')
                    recycle=gr.Checkbox(value=settings['recycle_videos'],label='Send deleted videos to the Windows Recycle Bin',
                                        info='Applies only to clips deleted in Refmod. Uncheck to use the app’s Deleted videos folder.',elem_classes='ggf-toggle')
                with gr.Group(visible=not remote):
                    active_model=gr.Textbox(value=video_profile.active_label(),label='Video generation model',interactive=False)
                    gr.Markdown('### GrizzlyMax INT4')
                    grizzly_path=gr.Textbox(label='GrizzlyMax folder or checkpoint',info='Browse below, or paste a path here and press Enter.')
                    link_grizzly=gr.Button('Link and Use GrizzlyMax Models')
                    gr.Markdown('### Standard MiniMax models')
                    folder=gr.Textbox(label='MiniMax folder or checkpoint',
                        value=settings.get('existing_model_location','') if not remote else '',
                        info='Choose a models folder to search its subfolders, or paste a .safetensors path and press Enter.')
                    browse_standard=gr.Button('Browse and Use MiniMax Models',variant='primary')
                    link_status=gr.Textbox(label='Model linking status',interactive=False)
                    link_job=gr.State('')
                gr.Markdown('### Model sets\nChoose what you want to do. Downloads reuse verified shared files and show the remaining size below.')
                models=gr.HTML(model_table())
                model_refresh=gr.Button('Refresh model status')
                with gr.Group(visible=not remote):
                    profile=gr.Radio([(values[0],key) for key,values in MODEL_SETS.items()],value=pika_profile.DEFAULT_DOWNLOAD,label='Model set to download or verify')
                    with gr.Row():
                        download=gr.Button('Download missing models',variant='primary')
                        reconnect_btn=gr.Button('Reconnect and resume',interactive=False)
                        verify=gr.Button('Verify model hashes')
                        stop_models=gr.Button('Stop model operation')
                    transfer_info=gr.HTML(elem_id='model-download-progress')
                maintenance_status=gr.Markdown()
                with gr.Group(visible=not remote):
                    gr.Markdown('### App updates')
                    with gr.Row():
                        check_update=gr.Button('Check for updates')
                        install_update=gr.Button('Update app')
                    result_file=cfg.APP/'runtime/update-result.json'
                    last_update=json.loads(result_file.read_text()).get('message','') if result_file.is_file() else ''
                    update_status=gr.Markdown(last_update)
                with gr.Accordion('Phone access',open=False):
                    gr.Markdown('Use your phone on the same network. The PC runs generation and must remain on. The local PC interface remains login-free. A blank password disables phone login. Changes apply after restart.')
                    network=gr.Checkbox(value=settings['phone_enabled'],label='Enable phone access',interactive=not remote,elem_classes='ggf-toggle')
                    username=gr.Textbox(value=settings['username'] if not remote else '',label='Phone username',interactive=not remote)
                    password=gr.Textbox(value=settings['password'] if not remote else '',type='password',label='Phone password',interactive=not remote)
                    save_net=gr.Button('Save phone settings',visible=not remote);network_status=gr.Markdown()
                with gr.Accordion('App controls and build information',open=False):
                    gr.Markdown(f'Version {cfg.VERSION}. Inference uses the bundled Comfy core without a ComfyUI server.')
                    gr.Markdown('Generation models and LoRAs stay loaded between matching jobs. Changing model or LoRA settings reloads them; Stop, Release, or closing the app frees them. VRAM can offload to RAM when needed.')
                    free=gr.Button('Release loaded models / free memory');free_status=gr.Markdown()
                    confirm=gr.Checkbox(False,label='Stopping the server closes local and phone access; restarting requires RUN.bat on this PC.')
                    end=gr.Button('Stop server');end_status=gr.Markdown()
        downloads=gr.File(file_count='multiple',label='Saved outputs',interactive=False)
        details=gr.Textbox(label='Result details',lines=5,interactive=False)
        log=gr.File(label='Job log',interactive=False)
        gr.HTML('<footer class="ggf-footer">Powered by MiniMax H3 · RefMod by Luisacaotica · Comfy inference core</footer>')
        media.change(lambda items:previews.render(items,media_view),media,media_view,trigger_mode='always_last',show_progress='minimal')
        upscale.change(lambda enabled:gr.update(visible=enabled),upscale,upscale_options,queue=False,show_progress='hidden')
        mode.change(lambda choice:[gr.update(visible=choice=='Compressed Reference') for _ in range(2)],mode,[pool,refinement],queue=False,show_progress='hidden')
        audio.change(lambda item:previews.render([item] if item else [],audio_view,True),audio,audio_view,trigger_mode='always_last',show_progress='minimal')
        imports.change(describe_imports,imports,import_view,queue=False)
        make.click(create,[token,media,audio,name,mode,concept,description,resolution,pool,latent_frames,refinement,max_tokens,max_frames,audio_seconds,audio_concept,layout],[activity,downloads,details],queue=False)
        bind_lora_controls(generation_loras,remote)
        bind_lora_controls(still_loras,remote)
        def pack_options(kind):
            roles={'Photos':['character','item','outfit','location','style','subject','reference'],
                   'Video':['motion','video','reference'],'Audio':['audio'],'Import':list(refpacks.ROLES)}[kind]
            return gr.update(choices=roles,value=roles[0]),gr.update(visible=kind in ('Video','Audio'))
        pack_kind.change(pack_options,pack_kind,[pack_role,pack_seconds],queue=False)
        pack_create.click(create_pack,[token,pack_media,pack_name,pack_kind,pack_role,pack_seconds],[activity,downloads,details],queue=False)
        save_scene.click(save_pack_scene,[token,pack_selection,scene_name],[activity,downloads,details],queue=False)
        refresh_packs.click(folder_selection,[reference_folder,selected,pack_selection],[selected,pack_selection],queue=False)
        gen_tab.select(folder_selection,[reference_folder,selected,pack_selection],[selected,pack_selection],queue=False)
        first_frame_tab.select(folder_selection,[still_folder,still_refs,still_packs],[still_refs,still_packs],queue=False)
        gr.on([still_refs.change,still_packs.change],first_frame_reference_labels,[still_refs,still_packs],[still_labels,still_shortcuts],
                          queue=False,trigger_mode='always_last')
        still_render.click(render_first_frame,[token,still_prompt,still_refs,still_packs,still_aspect,still_mp,still_seed,*still_loras[0]],
                           [still_job,still_status,still_preview,still_use],queue=False,api_name='render_first_frame')
        still_use.click(send_first_frame,[token,still_job,prompt,preset,last],
                        [first,selected,pack_selection,aspect,mp,tabs,video_settings],
                        queue=False,api_name='use_first_frame')
        clip_player.click(capture_clip_frame,[token,last,retention,refinesteps,batch],
                          [first,video_settings],queue=False).success(
                              None,None,None,js="()=>requestAnimationFrame(()=>document.querySelector('#first-frame')?.scrollIntoView({block:'center'}))",
                              queue=False)
        generation_fields=[prompt,selected,strength,retention,aspect,mp,duration,seed,preset,steps,upscale,upmp,refinesteps,first,last,batch,*slots,run_model,pack_selection,drive_audio,drive_start]
        go.click(generate,[token,*generation_fields],[activity,downloads,details],queue=False)
        quick_go.click(lambda *args:generate(*args,quick=True),[token,*generation_fields],[activity,downloads,details],queue=False)
        queue_panel.click(queue_action,token,[queue_panel,queue_marker],queue=False,show_progress='hidden')
        inspect.click(inspect_project,[token,pinned_key],[project_panel,facts,inspected_key],
                      js="(t,k)=>[t,document.querySelector('#clip-player video')?.dataset.key||'']",queue=False,show_progress='hidden').success(
                          None,None,None,js="()=>requestAnimationFrame(()=>document.querySelector('#project-details')?.scrollIntoView({block:'nearest'}))",queue=False)
        dismiss.click(lambda:(gr.update(visible=False),'',''),None,[project_panel,facts,inspected_key],queue=False)
        reuse.click(reuse_project,[token,inspected_key],generation_fields,queue=False)
        reuse_prompt.click(reuse_project,[token,pinned_key],generation_fields,
                          js="(t,k)=>[t,document.querySelector('#clip-player video')?.dataset.key||'']",
                          queue=False,show_progress='hidden').success(None,None,None,
                              js="()=>{const p=document.querySelector('#scene-and-sound textarea');if(p){p.focus({preventScroll:true});p.setSelectionRange(p.value.length,p.value.length);p.scrollIntoView({block:'center',behavior:'smooth'});}}",
                              queue=False)
        for stop in (stop1,stop2,stop_models):stop.click(guarded(runtime.stop),token,activity,queue=False)
        refresh.click(folder_selection,[reference_folder,selected,pack_selection],[selected,pack_selection],queue=False)
        def worker_action(stop=False):
            if remote:raise ValueError('Worker recovery is available on the PC interface.')
            return worker_recovery.recover(stop)
        inspect_workers.click(guarded(lambda:worker_action(False)),None,worker_status,queue=False)
        clear_workers.click(guarded(lambda:worker_action(True)),None,worker_status,queue=False)
        for folder_control,mods_control,packs_control,preview_control in (
            (reference_folder,selected,pack_selection,reference_thumbnails),
            (still_folder,still_refs,still_packs,still_thumbnails)):
            folder_control.change(folder_selection,[folder_control,mods_control,packs_control],[mods_control,packs_control],queue=False)
            gr.on([mods_control.change,packs_control.change],reference_library.render,[mods_control,packs_control],preview_control,queue=False)
        organizer_kind.change(lambda kind:gr.update(choices=reference_library.items(kind),value=[]),organizer_kind,organizer_selected,queue=False)
        organizer_refresh.click(lambda kind:gr.update(choices=reference_library.items(kind),value=[]),organizer_kind,organizer_selected,queue=False)
        organizer_selected.change(lambda kind,names:reference_library.render(names if kind=='RefMods' else [],names if kind=='RefPacks' else []),[organizer_kind,organizer_selected],organizer_preview,queue=False)
        organizer_save.click(guarded(lambda k,n,f:organize_references(k,n,f,remote)),[organizer_kind,organizer_selected,organizer_folder],[organizer_status,reference_folder,still_folder],queue=False)
        def recover_library_previews():
            if remote:raise ValueError('Recover thumbnails from the PC interface.')
            return reference_library.recover_previews()
        recover_previews.click(guarded(recover_library_previews),None,organizer_status,concurrency_id='preview-recovery').success(
            lambda k,n:reference_library.render(n if k=='RefMods' else [],n if k=='RefPacks' else []),[organizer_kind,organizer_selected],organizer_preview,queue=False)
        manager_refresh.click(lambda names:gr.update(choices=library(),value=[n for n in names or [] if n in library()]),manager_selected,manager_selected,queue=False)
        library_tab.select(lambda names:gr.update(choices=library(),value=[n for n in names or [] if n in library()]),manager_selected,manager_selected,queue=False)
        manager_selected.input(lambda:False,None,manager_confirm,queue=False)
        manager_delete.click(lambda names,confirmed,chosen:manage_refmods(names,confirmed,chosen,remote),[manager_selected,manager_confirm,selected],[manager_selected,selected,manager_confirm,manager_status],concurrency_id='refmod-delete',concurrency_limit=1)
        refmod_sort.click(reference_action,[token,selected],[selected,replace_panel,replace_target,replacement],queue=False,show_progress='hidden')
        replacement.input(replace_refmod,[token,selected,replace_target,replacement],[selected,replace_panel,replace_target],queue=False,show_progress='hidden')
        cancel_replace.click(lambda:(gr.update(interactive=True),gr.update(visible=False),''),None,[selected,replace_panel,replace_target],queue=False)
        gr.on([selected.change,strength.change,pack_selection.change],lambda n,s,p:reference_labels(n,s,packs=p),[selected,strength,pack_selection],[labels,shortcuts],queue=False,trigger_mode='always_last')
        import_button.click(import_mod,imports,import_status,queue=False)
        if not remote:
            fusion_choice.change(lambda key:(fusion_status_text(key),False),fusion_choice,
                                 [fusion_availability,fusion_delete],queue=False)
            fusion_add.click(lambda t,k:maintenance(t,'download',k,False),[token,fusion_choice],fusion_status,queue=False)
            fusion_remove.click(guarded(remove_fusion),[fusion_choice,fusion_delete],[fusion_status,models],queue=False).success(
                lambda:False,None,fusion_delete,queue=False)
        model_refresh.click(model_table,None,models,queue=False)
        if not remote:
            ui.load(lambda:cfg.read_settings().get('existing_model_location',''),None,folder,queue=False)
            for button,field,family in ((link_grizzly,grizzly_path,'grizzly'),(browse_standard,folder,'standard')):
                button.click(lambda t,p,f=family:start_model_link(t,p,f,remote,True),[token,field],[field,link_status,link_job],concurrency_id='model-picker')
                field.submit(lambda t,p,f=family:start_model_link(t,p,f,remote,False),[token,field],[field,link_status,link_job],queue=False)
        ui.load(video_profile.active_label,None,active_model,queue=False)
        ui.load(model_table,None,models,queue=False)
        reconnect_btn.click(lambda t:resume_connection(t,remote),token,None,queue=False)
        for button,action in ((download,'download'),(verify,'verify')):
            button.click(lambda t,p,a=action:maintenance(t,a,p,remote),[token,profile],maintenance_status,queue=False)
        save_net.click(save_network,[network,username,password],network_status,queue=False)
        check_update.click(lambda:check_app_update(remote),None,update_status,queue=False)
        install_update.click(lambda progress=gr.Progress():update_app(remote,progress),None,update_status,concurrency_id='app-update',concurrency_limit=1)
        if not remote:
            ui.load(lambda:cfg.read_settings()['recycle_videos'],None,recycle,queue=False)
            recycle.input(lambda enabled:cfg.update_settings(recycle_videos=enabled),recycle,None,queue=False)
        free.click(guarded(runtime.release),None,free_status,queue=False)
        end.click(stop_server,confirm,end_status,queue=False)
        restored=ui.load(restore,browser_token,[token,prompt,selected,aspect,mp,duration,seed,preset,upscale,media,audio,name,mode,concept,description,first,last,*slots,steps,run_model,strength,retention,upmp,refinesteps,batch,pack_selection,drive_audio,drive_start],js=RESTORE_JS,queue=False)
        restored.success(stitched_result,token,stitched,queue=False)
        restored.success(lambda key:runtime.load_workspace(key).get('first_frame_job',''),token,still_job,queue=False)
        send_facefix.click(send_to_facefix,[token,pinned_key],[fix_input,tabs],queue=False,
                          js="(t,k)=>[t,document.querySelector('#clip-player video')?.dataset.key||sessionStorage.getItem('minimax-refmod-gallery:'+localStorage.getItem('minimax-refmod-workspace'))||'']")
        fix_button.click(start_facefix,[token,pinned_key,fix_input],[fix_job,fix_status,fix_output],
                         js="(t,k,f)=>[t,document.querySelector('#clip-player video')?.dataset.key||sessionStorage.getItem('minimax-refmod-gallery:'+localStorage.getItem('minimax-refmod-workspace'))||'',f]")
        timer=gr.Timer(1)
        timer.tick(refresh_fusion_presets,[preset,fusion_inventory],[preset,fusion_inventory],
                   queue=False,show_progress='hidden')
        timer.tick(facefix_status,[token,fix_job],[fix_status,fix_output,fix_job],queue=False,show_progress='hidden')
        timer.tick(first_frame_status,[token,still_job,still_marker],
                   [still_status,still_preview,still_use,still_marker],queue=False,show_progress='hidden')
        timer.tick(generation_progress,[token,progress_marker],[generation_bar,progress_marker],queue=False,show_progress='hidden')
        if not remote:
            timer.tick(fusion_status_text,fusion_choice,fusion_availability,queue=False,show_progress='hidden')
            timer.tick(link_progress,[token,link_job],[link_status,link_job,active_model,models],queue=False,show_progress='hidden')
        timer.tick(poll,[token,last_seen],[activity,make,go,downloads,details,log,last_seen,models,transfer_info,reconnect_btn],queue=False)
        gallery.click(gallery_action,token,[gallery,gallery_keys],queue=False,show_progress='hidden')
        lineup.click(lineup_action,token,[lineup,lineup_marker,stitched],queue=False,show_progress='hidden')
        stitched.click(clear_stitched_preview,token,[stitched,lineup,lineup_marker],queue=False,show_progress='hidden')
        timer.tick(lineup_view,[token,lineup_marker],[lineup,lineup_marker],queue=False,show_progress='hidden')
        stitch_button.click(stitch_lineup,token,stitched,concurrency_id='shot-stitch',concurrency_limit=1)
        gif_button.click(convert_to_gif,[token,pinned_key,gif_caption,gif_font],gif_result,js="(t,k,c,f)=>[t,document.querySelector('#clip-player video')?.dataset.key||'',c,f]",concurrency_limit=1,show_progress='full')
        timer.tick(clip_gallery,[token,gallery_keys,pinned_key],[gallery,gallery_keys],js="(t,k,p)=>[t,k,sessionStorage.getItem('minimax-refmod-gallery:'+localStorage.getItem('minimax-refmod-workspace'))||'']",queue=False,show_progress='hidden')
        timer.tick(queue_view,[token,queue_marker],[queue_panel,queue_marker],queue=False)
    return ui

def launch(open_browser=True, online=False):
    settings=cfg.read_settings()
    runtime.restore_queue()
    for remote in ([False,True] if online or settings['phone_enabled'] else [False]):
        host='0.0.0.0' if remote and settings['phone_enabled'] else '127.0.0.1'
        start=7910 if remote else 7900
        for port in range(start,start+10):
            sock=socket.socket()
            try:sock.bind((host,port));sock.close();break
            except OSError:sock.close()
        else:raise RuntimeError(f'No free port in {start}–{start+9}.')
        ui=build_ui(remote)
        auth=(settings['username'],settings['password']) if remote and settings['password'] else None
        ui.launch(server_name=host,server_port=port,inbrowser=open_browser and not remote,prevent_thread_lock=True,share=online and remote,auth=auth,
            css=CSS,theme=theme(),allowed_paths=[str(cfg.JOBS.resolve()),str(cfg.OUTPUTS.resolve()),str(cfg.LIBRARY.resolve()),str(refpacks.ROOT.resolve())],show_error=True)
        SERVERS.append(ui)
        if not remote:(cfg.APP/'runtime/server-address.json').write_text(json.dumps({'port':port}))
        if remote and online:print(f'Online phone link: {ui.share_url}',flush=True)
        elif remote:print(f'Phone access: http://{socket.gethostbyname(socket.gethostname())}:{port}',flush=True)
    try:
        while True:time.sleep(1)
    except KeyboardInterrupt:
        runtime.shutdown_workers()
        for ui in SERVERS:ui.close()

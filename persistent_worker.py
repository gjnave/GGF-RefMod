"""One reusable inference process; callers serialize access with runtime.LOCK."""
import json, subprocess, sys
import psutil
from pathlib import Path
import config as cfg
import pika_profile

PROCESS = None
KEY = None


def signature(request):
    """Restart on weight/adapter changes, never reuse incompatible Comfy runtimes."""
    preset = cfg.saved_preset(request)
    if request['kind'] not in ('generate', 'first_frame'):
        preset = 'creator'
    elif preset != 'turbo_draft':
        active = [p for p,s in zip(request.get('mods',[]),request.get('strengths',[])) if s > 0]
        preset = pika_profile.resolve(preset, active)
    files = []
    paths = [cfg.model_file(k) for k in cfg.FILES if k not in cfg.FUSION_PRESETS or k == preset]
    paths += [Path(a['path']) for a in request.get('loras',[])]
    profile = request.get('video_profile',{})
    if profile.get('path'):
        paths.append(Path(profile['path']))
    for path in paths:
        try:
            stat = path.stat()
            files.append((str(path.resolve()),stat.st_size,stat.st_mtime_ns))
        except FileNotFoundError:
            files.append((str(path),None,None))
    return json.dumps([preset,profile,request.get('loras',[]),files],sort_keys=True)


def close():
    global PROCESS, KEY
    process = PROCESS
    if process is None:
        return
    if process.poll() is None:
        try:
            children=psutil.Process(process.pid).children(recursive=True)
        except psutil.NoSuchProcess:
            children=[]
        subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True,
                                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            raise RuntimeError('Could not release the inference worker. Use Worker recovery.')
        _,alive=psutil.wait_procs(children,timeout=10)
        if alive:
            raise RuntimeError('An inference child is still releasing memory. Use Worker recovery before starting again.')
    for pipe in (process.stdin,process.stdout):
        if pipe is not None:
            pipe.close()
    PROCESS = KEY = None


def acquire(request):
    global PROCESS, KEY
    key = signature(request)
    reused = PROCESS is not None and PROCESS.poll() is None and KEY == key
    if not reused:
        close()
        PROCESS = subprocess.Popen([sys.executable,'-u',str(cfg.APP/'core_worker.py'),'--serve','--watch-app'],
                                   cwd=cfg.APP,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1,
                                   creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        KEY = key
    path = request.get('worker_request_path',str(Path(request['job_dir'])/'request.json'))
    PROCESS.stdin.write(json.dumps({'request':path})+'\n')
    PROCESS.stdin.flush()
    return PROCESS, reused

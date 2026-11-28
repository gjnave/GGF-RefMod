"""Non-moving library folders and small, durable reference previews."""
from pathlib import Path
import base64, hashlib, html, json, threading, uuid
import config as cfg
import refpacks

CATALOG = cfg.APP / 'runtime' / 'reference-folders.json'
PREVIEWS = cfg.LIBRARY / '.previews'
LOCK = threading.RLock()


def items(kind):
    root = cfg.LIBRARY if kind == 'RefMods' else refpacks.ROOT
    return sorted((p.relative_to(root).as_posix() for p in root.rglob('*.safetensors')), key=str.casefold)


def read():
    if not CATALOG.exists():
        return {}
    return json.loads(CATALOG.read_text(encoding='utf-8'))


def folders():
    with LOCK:
        return ['All', 'Unfiled'] + sorted(set(read().values()), key=str.casefold)


def filtered(kind, folder, selected):
    available = items(kind)
    with LOCK:
        catalog = read()
    visible = [n for n in available if folder == 'All' or
               catalog.get(kind + ':' + n, 'Unfiled') == folder]
    # Keep selected references even when browsing another folder; retain their order.
    return list(dict.fromkeys(visible + [n for n in selected or [] if n in available]))


def assign(kind, names, folder):
    folder = str(folder or '').strip()
    if not folder or len(folder) > 80 or folder == 'All' or any(ord(c) < 32 for c in folder):
        raise ValueError('Enter a folder name of 1–80 characters, or Unfiled.')
    if not names or any(n not in items(kind) for n in names):
        raise ValueError('Select available references to organize.')
    with LOCK:
        catalog = read()
        for name in names:
            key = kind + ':' + name
            if folder == 'Unfiled':
                catalog.pop(key, None)
            else:
                catalog[key] = folder
        CATALOG.parent.mkdir(parents=True, exist_ok=True)
        temp = CATALOG.with_name(CATALOG.name + '.' + uuid.uuid4().hex + '.tmp')
        temp.write_text(json.dumps(catalog, indent=2), encoding='utf-8')
        temp.replace(CATALOG)
    return f'Organized {len(names)} reference(s) in {folder}. Model files remain in place.'


def preview_path(kind, name):
    key = hashlib.sha256((kind + ':' + name).encode()).hexdigest()
    return PREVIEWS / (key + '.jpg')


def save_preview(kind, files, sources):
    """Best effort: absent audio/image previews must never fail model creation."""
    from PIL import Image, ImageOps
    root = (cfg.LIBRARY if kind == 'RefMods' else refpacks.ROOT).resolve()
    for source in sources or []:
        try:
            with Image.open(source) as original:
                frame = ImageOps.exif_transpose(original).convert('RGB')
                frame.thumbnail((256, 256))
        except Exception:
            if Path(source).suffix.lower() not in ('.mp4', '.mov', '.webm', '.mkv', '.avi'):
                continue
            try:
                import av
                with av.open(str(source)) as video:
                    frame = next(video.decode(video=0)).to_image().convert('RGB')
                    frame.thumbnail((256, 256))
            except Exception:
                continue
        PREVIEWS.mkdir(parents=True, exist_ok=True)
        count = 0
        for file in files:
            path = Path(file).resolve()
            if path.is_relative_to(root) and path.is_file() and path.suffix == '.safetensors':
                dest = preview_path(kind, path.relative_to(root).as_posix())
                frame.save(dest, format='JPEG', quality=85)
                count += 1
        return count
    return 0


def recover_previews():
    count = 0
    for status in sorted(cfg.JOBS.glob('*/status.json')):
        try:
            state = json.loads(status.read_text(encoding='utf-8'))
            request = json.loads((status.parent / 'request.json').read_text(encoding='utf-8'))
            result = state.get('result', {})
            files = result.get('files', [])
            kind = 'RefMods' if request.get('kind') == 'create' else 'RefPacks'
            root = (cfg.LIBRARY if kind == 'RefMods' else refpacks.ROOT).resolve()
            missing = [f for f in files if Path(f).resolve().is_relative_to(root)
                       and not preview_path(kind, Path(f).resolve().relative_to(root).as_posix()).exists()]
            sources = [result['preview']] if result.get('preview') else []
            count += save_preview(kind, missing, sources + request.get('media', [])) if missing else 0
        except (ValueError, OSError, KeyError, TypeError):
            continue
    return f'Recovered {count} preview(s). References without surviving source images or videos show a placeholder.'


def render(mods=None, packs=None):
    cards = []
    for kind, names in [('RefMods', mods), ('RefPacks', packs)]:
        for name in names or []:
            if name not in items(kind):
                continue
            path = preview_path(kind, name)
            label = html.escape(name)
            picture = '<div style="padding:24px;color:#9db0cc">No source preview</div>'
            if path.is_file():
                uri = base64.b64encode(path.read_bytes()).decode()
                picture = f'<img src="data:image/jpeg;base64,{uri}" alt="Source preview: {label}" style="width:100%;height:128px;object-fit:contain">'
            cards.append(f'<figure title="{label}" style="margin:0;padding:8px;border:1px solid #344b6e;border-radius:8px">{picture}<figcaption style="overflow-wrap:anywhere">{label}</figcaption></figure>')
    return '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,180px));gap:8px">' + ''.join(cards) + '</div>'

"""Recover workers abandoned by this installation, without touching live jobs."""
import os
from pathlib import Path
import psutil
from config import APP


def script_matches(process, filename):
    try:
        expected = (APP / filename).resolve()
        for arg in process.cmdline()[1:]:
            if Path(arg).name.lower() != filename.lower():
                continue
            path = Path(arg)
            if not path.is_absolute():
                path = Path(process.cwd()) / path
            if path.resolve() == expected:
                return True
    except (psutil.Error, OSError):
        pass
    return False


def is_orphan(process, protected):
    try:
        if process.pid in protected or not script_matches(process, 'core_worker.py'):
            return False
        # Fail closed if ancestry cannot be inspected.
        for parent in process.parents():
            if parent.pid in protected or script_matches(parent, 'app.py'):
                return False
        return True
    except psutil.Error:
        return False


def inspect(protected=()):
    return [p for p in psutil.process_iter() if is_orphan(p, set(protected) | {os.getpid()})]


def recover(stop=False):
    import runtime
    with runtime.LOCK:
        protected = {p.pid for p in runtime.PROCESSES.values() if p.poll() is None}
        candidates = inspect(protected)
        if not stop:
            return (f'Found {len(candidates)} orphan worker process(es). Click Clear orphaned workers to release them.'
                    if candidates else 'No orphaned workers found. Workers attached to a running app are protected.')
        stopped = []
        errors = []
        # Children first; psutil binds kill to process identity, guarding PID reuse.
        candidates.sort(key=lambda p: len(p.parents()), reverse=True)
        for process in candidates:
            try:
                if is_orphan(process, protected):
                    process.kill()
                    process.wait(timeout=5)
                    stopped.append(process.pid)
            except psutil.NoSuchProcess:
                pass
            except psutil.Error as exc:
                errors.append(f'{process.pid}: {exc}')
        remaining = inspect(protected)
    message = f'Stopped {len(stopped)} orphan worker process(es); {len(remaining)} remain. Active jobs and queued requests were preserved.'
    return message + (' Could not stop: ' + '; '.join(errors) if errors else '')

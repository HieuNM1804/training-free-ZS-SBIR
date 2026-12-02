"""Snapshot diagnostics, wait for the exact cache-recovery process, then run."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

P = Path('/kaggle/working/clip-rank')
O = P / 'spatial-spectrum-v1'
S = P / 'spatial-spectrum-source'


def state(phase, **values):
    temporary = O / 'pipeline.tmp'
    temporary.write_text(json.dumps(dict(phase=phase, pid=os.getpid(), time=time.time(), **values), indent=2))
    temporary.replace(O / 'pipeline.json')


def main():
    O.mkdir(exist_ok=True)
    with (O / 'run.lock').open('x') as lock:
        lock.write(str(os.getpid()))
    snapshot = O / ('source-' + str(os.getpid()))
    snapshot.mkdir()
    for path in S.iterdir():
        if path.is_file():
            shutil.copy2(path, snapshot / path.name)
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.iterdir()}
    (O / 'source-manifest.json').write_text(json.dumps(manifest, indent=2))
    try:
        for split in ['sketchy_1', 'sketchy_2', 'tuberlin']:
            jobs = []
            for gpu, role in enumerate(['sketch', 'photo']):
                with (O / (split + '-' + role + '.log')).open('x') as log:
                    process = subprocess.Popen([sys.executable, '-u', str(snapshot / 'run.py'), split, role],
                        cwd=snapshot, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
                        stdout=log, stderr=subprocess.STDOUT)
                jobs.append((role, process))
            state('running', split=split, workers={role: p.pid for role, p in jobs}, source=str(snapshot))
            codes = [p.wait() for _, p in jobs]
            assert codes == [0, 0], codes
        subprocess.run([sys.executable, '-u', str(snapshot / 'analyze.py')], cwd=snapshot, check=True)
        state('complete', source=str(snapshot))
    except Exception:
        state('failed', error=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()

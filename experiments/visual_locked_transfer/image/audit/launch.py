"""Stage only reviewed dependencies, omitting evaluator code and class lists."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import os, sys, subprocess

HERE = Path(__file__).resolve().parent
CK = Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32')
SHA = '40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
FILES = ["experiments/one_sketch/paths.py",'experiments/one_sketch/worker.py', 'experiments/one_sketch/visual.py']
EXTRA = ["experiments/one_sketch/path_pairs.py",'tf_sbir/data.py','tf_sbir/metrics.py','experiments/one_sketch/evaluate.py','experiments/one_sketch/diagnostics.py','experiments/one_sketch/strict86.py']


def digest(p):
    raw = p.read_bytes()
    return sha256(raw.replace(b'\r\n', b'\n') if p.suffix == '.py' else raw).hexdigest()


def manifest(root):
    return {**{name:digest(root/name) for name in FILES+EXTRA},
            **{'audit/'+n:digest(HERE/n) for n in ('launch.py','probe.py','guard.py','ranks.py')}}


def stage(root, dest, lock):
    if manifest(root) != lock:
        raise ValueError('manifest mismatch')
    dest.mkdir()
    for name in FILES:
        path = dest/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((root/name).read_bytes())
        if digest(path) != lock[name]:
            raise ValueError(name)
    (dest/'tf_sbir').mkdir()
    for name in ('experiments','experiments/one_sketch','tf_sbir'):
        (dest/name/'__init__.py').touch()
    constants = {}
    for node in ast.parse((root/'tf_sbir/data.py').read_bytes()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
            if key in ('CLIP_MEAN','CLIP_STD'):
                constants[key] = ast.literal_eval(node.value)
    if len(constants) != 2:
        raise ValueError('normalization')
    (dest/'tf_sbir/data.py').write_text(''.join(f'{k} = {v!r}\n' for k,v in constants.items()))
    tree = ast.parse((dest/'experiments/one_sketch/worker.py').read_bytes())
    return next(ast.literal_eval(x.value) for x in tree.body if isinstance(x, ast.Assign)
                and isinstance(x.targets[0],ast.Name) and x.targets[0].id=='MODES')

from contextlib import contextmanager


@contextmanager
def launch(dest, scratch, err, blocked, resources=CK):
    scratch.mkdir(mode=0o700)
    for p in blocked:
        fd = os.open(p, os.O_RDONLY)
        os.close(fd)
    env = {k:v for k,v in os.environ.items() if k in ('PATH','LANG','CUDA_VISIBLE_DEVICES','LD_LIBRARY_PATH')}
    env.update(TMPDIR=str(scratch), HOME=str(scratch), CUDA_CACHE_DISABLE='1')
    cfg = dict(resources=str(resources), blocked=list(map(str, blocked)),
               allowed=[str(dest/'experiments/one_sketch/worker.py')])
    with subprocess.Popen([sys.executable,'-IBu',str(HERE/'guard.py')], cwd=dest, env=env,
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,close_fds=True) as w:
        try:
            w.stdin.write(json.dumps(cfg).encode()+b'\n')
            w.stdin.flush()
            proof = json.loads(w.stdout.readline())
            if proof['checks'] != [13]*len(blocked) or proof['abi'] < 1:
                raise RuntimeError('startup isolation failed')
            yield w, proof
        finally:
            if w.poll() is None:
                w.kill()

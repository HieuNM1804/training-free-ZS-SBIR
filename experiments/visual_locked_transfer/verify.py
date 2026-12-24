import hashlib,sys,platform,json,subprocess as sp,os
from pathlib import Path
from importlib.metadata import version
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha('lock.json')==sys.argv[1]
l=json.loads(Path('lock.json').read_bytes());c=l['inventory'];assert all(sha(k)==v for k,v in l['files'].items())
assert platform.python_version()==c['python'] and all(version(k)==v for k,v in c['versions'].items())
assert sha('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt')==c['ck']
print('verified',sys.argv[1],os.environ['P117_SPLIT'],flush=True)
sp.check_call([sys.executable,'-Bu','-m','experiments.one_sketch.evaluate'],cwd='image')

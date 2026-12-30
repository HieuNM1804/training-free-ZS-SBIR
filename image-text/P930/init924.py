from experiments.one_sketch.evaluate import INPUT, data
from pathlib import Path
import numpy as np,json,sys,hashlib,subprocess as sp
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;meta=json.loads((root/'expected.json').read_text())[k]
cs=sorted(data.UNSEEN_CLASSES['sketchy_'+str(k+1)])
def get(z,key):
 paths=sorted(map(Path,data.collect_paths(INPUT,cs,z)[0]));assert hashlib.sha256(chr(10).join(x.relative_to(INPUT).as_posix()for x in paths).encode()).hexdigest()==meta[key];return np.array([cs.index(f.parent.name)for f in paths])
np.savez_compressed('labels.npz',p=get('photo','psha'),q=get('sketch','qsha')[meta['idx']]);Path('cache.json').write_text(json.dumps({'N':meta['n']}));sp.run([sys.executable,'-Bu','../p871.py',str(k)],check=True)

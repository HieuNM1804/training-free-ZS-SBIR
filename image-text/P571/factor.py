from pathlib import Path
import numpy as np,json,sys
from factor558 import EXPECTED
k=int(sys.argv[1]);m=EXPECTED[k];m.pop('idx');meta=json.loads(Path('encoded.json').read_bytes());assert all(m[a]==meta[a]for a in m)
q=np.memmap('posterior_q.bin','<f4','r',shape=(m['nq'],32875));gap=[]
for v in q:
 t=np.partition(v,-2)[-2:];gap.append(t[1]-t[0])
ref=np.load('p567.npz');assert str(ref['qsha'])==m['qsha'];assert len(gap)==len(ref['y'])
np.savez_compressed('p571.npz',g=gap,qsha=m['qsha']);print('done',flush=True)

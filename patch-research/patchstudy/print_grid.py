from send import run,R
import sys,json,csv
code='''
import numpy as np,hashlib,json
from pathlib import Path
p=Path('/content/fp80_b32/patchstudy');tag='grid'
for j in '12':
 fn=p/f'{tag}_{j}.npz';log=(p/(tag+'.log')).read_text()
 if not fn.exists():print(log[-450:]);break
 z=np.load(fn);sha=hashlib.sha256(fn.read_bytes()).hexdigest();assert sha in log;a=z['ap'].astype(float);print(j,sha,a[:,2:].mean(0).reshape(6,11).round(3))
'''
print(run(code,'Compare photo and sketch depth'))

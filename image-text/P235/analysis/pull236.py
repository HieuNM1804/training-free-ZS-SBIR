from collect235 import *
import time
base='/kaggle/working/visual236b'
def status():
    return remote(f"r=Path('{base}');print([(r/str(j)/'done.json').exists() for j in [0,1]]);print(sp.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader']).decode());print(' '.join((r/str(j)/'log').read_text()[-630:] for j in [0,1]))")
if __name__=='__main__':
 for j in range(75):
    s=status();print(s if j==0 else s[-140:],flush=True)
    if 'Traceback' in s or 'Error:'in s:raise RuntimeError('failed')
    if '[True, True]' in s:break
    time.sleep(30)
 else:raise RuntimeError('timeout')
 for i in range(2):
    for name in ['done.json','check.npz']:getfile(f'{base}/{i}/{name}',f'paired{i}_'+name)
 print('paired saved')

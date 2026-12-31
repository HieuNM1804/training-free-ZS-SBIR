from send import run,R
import time

def remote(code,tag='Stroke grid progress'):
    for step in range(4):
        try:
            x=run(code,tag)
            if x.strip():return x
        except AssertionError as ex:
            if 'busy' not in str(ex): raise
        time.sleep(3)
    raise TimeoutError('Notebook progress')
if __name__=='__main__':
    print(remote('''from pathlib import Path as _Gr
_gr=_Gr('/content/fp80_b32')
print([(p.name,p.stat().st_size) for p in _gr.iterdir() if p.is_file()])
for f in [_gr/'fetch.log',*sorted((_gr/'patchstudy').glob('*.log'))]:print(f.name,f.read_text()[-900:])'''))

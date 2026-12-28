from collect235 import *
import time
if __name__=='__main__':
    for _ in range(42):
        info=remote(f"rp=Path('{RP}');print(int((rp/'done.json').exists()));print((rp/'log').read_text()[-150:]);print(sp.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader']).decode())");print(info,flush=True)
        if info.strip().startswith('1'):break
        time.sleep(20)
    else:raise RuntimeError('No completion message')
    src=(C/'evaluator235.py').read_text()
    print(remote(f"exec({src!r},e235:=dict());e235['measure'](Path('{RP}'),{token_ids()});print((Path('{RP}')/'measured.npz').stat().st_size)"))
    for n in ['done.json','measured.npz']:getfile(RP+'/'+n,n)
    print('Saved',sha((R/'measured.npz').read_bytes()))

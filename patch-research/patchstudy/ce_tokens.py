"""Rebuild the 50 unlabeled sketch tokens with the original frozen encoder."""
from allpatch import *
import time, json

@t.inference_mode()
def cache():
    for _ in range(180):
        path=Path('gallery_fp.log')
        if path.is_file() and 'DONE' in path.read_text():break
        time.sleep(4)
    else: raise TimeoutError('Missing photo FP gallery')
    model=AllPatches(load());log('device',t.cuda.get_device_name())
    for j in '12':
        _,g,gl,q,y=paths('sketchy_'+j);h=hashlib.sha256();n=0
        file=Path('ce_tokens'+j+'.npy');assert not file.exists()
        d=np.lib.format.open_memmap(file,mode='w+',dtype='float32',shape=(len(q),50,512))
        for v,_ in query_stream(model,q,h):
            end=n+len(v);d[n:end]=v.cpu().numpy();n=end
            if n%4096==0:log(j,n)
        d.flush();del d
        assert n==len(q) and h.hexdigest()=={'1': '1222507dcb5696c48a7b3e9fb8ace5ee232249111ba91d8e745ce12db42021f9', '2': 'a3c7dabcfd1385a52c8bb5ac0edfac6f5170a1a4be77d92209530672f98c9751'}[j]
        with file.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
        log('cached',j,n,sha,h.hexdigest())
    log('DONE')
if __name__=='__main__':cache()

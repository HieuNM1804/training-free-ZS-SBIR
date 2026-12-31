from send import R,run
from pathlib import Path
import hashlib,base64,sys,json,numpy as np

def fetch(tag,j):
    assert tag.isidentifier() and j in ('1','2')
    dst=R/(tag+'_'+j+'_ap.npz')
    msg='''import numpy as np,hashlib,base64,io
from pathlib import Path as _PS
_dr=_PS('/content/fp80_b32/patchstudy');_fr=_dr/('TAG_J.npz')
assert hashlib.sha256(_fr.read_bytes()).hexdigest() in (_dr/'TAG.log').read_text()
with np.load(_fr) as _zr:
 _bf=io.BytesIO();np.savez_compressed(_bf,ap=_zr['ap'],y=_zr['y'],names=_zr['names'],rgb=_zr['rgb']);_apb=_bf.getvalue()
print(len(_apb),hashlib.sha256(_apb).hexdigest())'''.replace('TAG',tag).replace('_J.npz','_'+j+'.npz')
    length,sha=run(msg,'Summary data setup').split();size=int(length)
    if not dst.exists():
        buf=bytearray()
        for i in range(0,size,42000):
            enc=run(f'print(base64.b64encode(_apb[{i}:{i+42000}]).decode())','Summary data piece')
            buf+=base64.b64decode(enc.strip(),validate=True)
        assert hashlib.sha256(buf).hexdigest()==sha;dst.write_bytes(buf)
    assert hashlib.sha256(dst.read_bytes()).hexdigest()==sha;print(dst.name,sha)
    return sha
if __name__=='__main__':
    tag=sys.argv[1];(R/(tag+'.audit.json')).write_text(json.dumps({j:fetch(tag,j) for j in '12'},indent=2))

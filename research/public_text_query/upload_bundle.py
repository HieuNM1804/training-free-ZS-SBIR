"""Upload a local evidence/source archive; execute extraction only on Kaggle."""
from pathlib import Path
import argparse,base64,hashlib
from upload_resource import submit

def main():
    parser=argparse.ArgumentParser();parser.add_argument('archive',type=Path)
    parser.add_argument('--start',type=int,default=0);args=parser.parse_args()
    raw=args.archive.read_bytes();digest=hashlib.sha256(raw).hexdigest()
    parts=[raw[i:i+512000] for i in range(0,len(raw),512000)]
    for index,part in enumerate(parts):
        if index<args.start:continue
        payload=base64.b64encode(part).decode()
        code="from pathlib import Path\nimport base64\np=Path('/kaggle/working/clip-rank/resource-transfer/"+digest+"');p.mkdir(parents=True,exist_ok=True)\n"
        code+=f"(p/'{index:04d}.part').write_bytes(base64.b64decode('{payload}'))\nprint('PART',{index},{len(part)})\n"
        submit(code,'residual-bundle-part')
    code=f'''from pathlib import Path
import hashlib,io,json,zipfile
p=Path('/kaggle/working/clip-rank')
raw=b''.join((p/'resource-transfer/{digest}'/('%04d.part'%i)).read_bytes() for i in range({len(parts)}))
assert hashlib.sha256(raw).hexdigest()=='{digest}'
with zipfile.ZipFile(io.BytesIO(raw)) as z:
 assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist())
 manifest=json.loads(z.read('residual-bundle-manifest.json'))
 assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items())
 z.extractall(p)
print('BUNDLE_VERIFIED','{digest}',len(raw),len(manifest))
'''
    submit(code,'residual-bundle-complete')

if __name__=='__main__':main()

"""Download a named Kaggle artifact through bounded bridge messages, verifying hashes."""
from pathlib import Path
import argparse,base64,hashlib,json,time,uuid
from bridge_client import ROOT

def query(code):
    ident='kaggle_download_'+uuid.uuid4().hex[:12]
    target=ROOT/'jobs'/(ident+'.json')
    job=dict(id=ident,notebook_path='training-free.ipynb',timeout_seconds=120,code=code)
    temporary=target.with_suffix('.tmp');temporary.write_text(json.dumps(job));temporary.replace(target)
    output=ROOT/'results'/(ident+'.json');deadline=time.monotonic()+55
    while not output.exists():
        if time.monotonic()>deadline:raise TimeoutError('Inspect pending job '+ident)
        time.sleep(0.25)
    result=json.loads(output.read_text(encoding='utf-8-sig'))
    assert result['status']=='ok',result.get('error')
    text=''.join(i.get('data','') for o in result['outputs'] for i in o['items'])
    return json.loads(text)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('remote');parser.add_argument('local',type=Path)
    args=parser.parse_args()
    assert args.remote.startswith('/kaggle/working/clip-rank/') and '..' not in Path(args.remote).parts
    prefix='from pathlib import Path\nimport json,base64,hashlib\np=Path('+repr(args.remote)+')\n'
    manifest=query(prefix+"print(json.dumps(dict(size=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())))")
    args.local.parent.mkdir(parents=True,exist_ok=True)
    if args.local.exists() and hashlib.sha256(args.local.read_bytes()).hexdigest()==manifest['sha256']:
        print('ALREADY_VERIFIED',args.local);return
    temp=args.local.with_suffix(args.local.suffix+'.partial')
    with temp.open('wb') as stream:
        for offset in range(0,manifest['size'],384000):
            result=query(prefix+f"with p.open('rb') as f:\n f.seek({offset});b=f.read(384000)\nprint(json.dumps(dict(data=base64.b64encode(b).decode(),sha256=hashlib.sha256(b).hexdigest())))")
            block=base64.b64decode(result['data']);assert hashlib.sha256(block).hexdigest()==result['sha256']
            stream.write(block);print('TRANSFER',offset+len(block),manifest['size'],flush=True)
    assert temp.stat().st_size==manifest['size']
    assert hashlib.sha256(temp.read_bytes()).hexdigest()==manifest['sha256']
    temp.replace(args.local)
    args.local.with_suffix(args.local.suffix+'.sha256').write_text(manifest['sha256'])
    print('VERIFIED',args.local,manifest['sha256'],flush=True)

if __name__=='__main__':main()

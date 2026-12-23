"""Transfer a pinned public resource through bounded notebook bridge jobs."""
from pathlib import Path
import argparse, base64, hashlib, json, time, uuid
from bridge_client import ROOT, display


def submit(code, label):
    ident = 'kaggle_' + label + '_' + uuid.uuid4().hex[:12]
    job = dict(id=ident, notebook_path='training-free.ipynb', timeout_seconds=120, code=code)
    target = ROOT / 'jobs' / (ident + '.json')
    data = json.dumps(job)
    assert len(data.encode()) < 1024 * 1024
    tmp = target.with_suffix('.tmp')
    tmp.write_text(data, encoding='utf-8')
    tmp.replace(target)
    output = ROOT / 'results' / (ident + '.json')
    deadline = time.monotonic() + 55
    while not output.exists():
        if time.monotonic() > deadline:
            raise TimeoutError('Inspect pending job before retrying: ' + ident)
        time.sleep(0.25)
    result = json.loads(output.read_text(encoding='utf-8-sig'))
    display(result)
    assert result['status'] == 'ok', result.get('error')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('file', type=Path)
    args = parser.parse_args()
    raw = args.file.read_bytes()
    expected = hashlib.sha256(raw).hexdigest()
    count = 0
    for offset in range(0, len(raw), 512000):
        block = raw[offset:offset+512000]
        payload = base64.b64encode(block).decode()
        code = "from pathlib import Path\nimport base64\np=Path('/kaggle/working/clip-rank/resource-transfer');p.mkdir(exist_ok=True)\n"
        code += f"(p/'wordnet-{count:04d}.part').write_bytes(base64.b64decode('{payload}'))\nprint('PART',{count},{len(block)})\n"
        submit(code, 'wordnet-part')
        count += 1
    code = f'''from pathlib import Path
import hashlib,io,zipfile
p=Path('/kaggle/working/clip-rank')
raw=b''.join((p/'resource-transfer'/('wordnet-%04d.part'%i)).read_bytes() for i in range({count}))
assert hashlib.sha256(raw).hexdigest()=='{expected}'
target=p/'public-glossary/nltk_data/corpora';target.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(io.BytesIO(raw)) as z:
 assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist())
 z.extractall(target)
print('RESOURCE_VERIFIED','{expected}',len(raw))
'''
    submit(code, 'wordnet-complete')


if __name__ == '__main__':
    main()

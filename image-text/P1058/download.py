import requests,re,hashlib
from pathlib import Path
source='https://raw.githubusercontent.com/openai/CLIP/main/clip/clip.py'
t=requests.get(source,timeout=30);t.raise_for_status()
url=re.search(r'https://openaipublic.azureedge.net/clip/models/[0-9a-f]{64}/ViT-B-16.pt',t.text)[0]
print(url,flush=True)
ck=Path('ViT-B-16.pt');temp=Path('checkpoint.part')
if not ck.exists():
 with requests.get(url,stream=True,timeout=120) as r:
  r.raise_for_status()
  with temp.open('wb') as f:
   for b in r.iter_content(1048576):f.write(b)
 assert hashlib.file_digest(temp.open('rb'),'sha256').hexdigest()==url.split('/')[-2]
 temp.rename(ck)
print(ck.stat().st_size,hashlib.file_digest(ck.open('rb'),'sha256').hexdigest(),flush=True)

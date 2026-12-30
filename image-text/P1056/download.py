import hashlib,requests,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
urls={'v2s':'dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth','v1s':'dino/dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth','v1b':'dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth','v2b':'dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth'}
def get(n):
 try:
  path=Path(n+'.pth');part=Path(n+'.part');url='https://dl.fbaipublicfiles.com/'+urls[n]
  if not path.exists():
   with requests.get(url,stream=True,timeout=120) as r:
    r.raise_for_status()
    with part.open('wb') as o:
     for b in r.iter_content(1048576):o.write(b)
   part.rename(path)
  print(n,path.stat().st_size,hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),flush=True)
 except Exception as e:print(n,str(e)[:300],flush=True)
with ThreadPoolExecutor(3) as pool:list(pool.map(get,urls))

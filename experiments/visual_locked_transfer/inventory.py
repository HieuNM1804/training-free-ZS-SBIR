def inspect117():
 from pathlib import Path
 import hashlib,json,sys,platform,importlib.metadata as im
 def sha(x):return hashlib.sha256(x).hexdigest()
 out=dict(versions={k:im.version(k) for k in ('torch','torchmetrics','numpy','Pillow','numba','torchvision')},python=platform.python_version(),ck=sha(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt').read_bytes()),splits={})
 for split,classes in {'sketchy_2': ('bat', 'cabin', 'cow', 'dolphin', 'door', 'giraffe', 'helicopter', 'mouse', 'pear', 'raccoon', 'rhinoceros', 'saw', 'scissors', 'seagull', 'skyscraper', 'songbird', 'sword', 'tree', 'wheelchair', 'windmill', 'window'), 'tuberlin': ('helicopter', 'wrist-watch', 'mermaid', 'mosquito', 'pear', 'couch', 'hammer', 'airplane', 'house', 'baseball bat', 'toilet', 'panda', 'butterfly', 'mug', 'wineglass', 'motorbike', 'eyeglasses', 'hot air balloon', 'cup', 'skull', 'truck', 'palm tree', 'cell phone', 'horse', 'sailboat', 'suv', 'church', 'floor lamp', 'bus', 'tv')}.items():
  root=Path('/kaggle/input/datasets/b20dccn616nguynhutun')/('tuberlin' if split=='tuberlin' else 'sketchy/Sketchy')
  rec=out['splits'][split]=dict(root=str(root),classes=sorted(classes))
  for r in ('photo','sketch'):
   ids=[]
   for x in sorted(classes):
    fs=sorted(k.relative_to(root).as_posix() for k in (root/r/x).glob('*') if k.is_file() and not k.name.startswith('.'));assert fs,x
    ids.extend(fs)
   rec[r]=[len(ids),sha(chr(10).join(ids).encode())]
 print(json.dumps(out))
inspect117()
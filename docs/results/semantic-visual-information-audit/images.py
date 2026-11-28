import pathlib,sys,json,torch
from PIL import Image
from torch.utils.data import DataLoader,Dataset
from torchvision.transforms import Compose,Resize,ToTensor,Normalize
from torch.nn.functional import normalize
p=pathlib.Path('/kaggle/working/clip-rank')
data=pathlib.Path('/kaggle/input/datasets/b20dccn616nguynhutun/sketchy/Sketchy')
splits=json.loads((p/'classes.json').read_text())
class Images(Dataset):
 def __init__(self,paths):self.paths=paths
 def __len__(self):return len(self.paths)
 def __getitem__(self,i):
  with Image.open(self.paths[i]) as f:return transform(f.convert('RGB'))
transform=Compose([Resize((224,224)),ToTensor(),Normalize((.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))])
def worker(i):
 model=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cuda').eval()
 cats=sorted(set(sum(list(splits.values()),[])))
 for role in ('photo','sketch'):
  paths=sorted(x for c in cats for x in (data/role/c).iterdir() if x.suffix.lower() in ('.png','.jpg','.jpeg'))[i::4]
  out=[];flips=[]
  for x in DataLoader(Images(paths),batch_size=192,num_workers=6,pin_memory=True):
   x=x.cuda(non_blocking=True).half();out.append(normalize(model.encode_image(x).float()).cpu())
   if role=='sketch':flips.append(normalize(model.encode_image(x.flip([-1])).float()).half().cpu())
  torch.save((list(map(str,paths)),torch.cat(out),torch.cat(flips) if flips else None),p/f'{role}-{i}.pt')
if __name__=='__main__':
 with torch.inference_mode():worker(int(sys.argv[1]))

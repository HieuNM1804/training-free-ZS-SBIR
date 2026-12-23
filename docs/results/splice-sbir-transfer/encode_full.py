from pathlib import Path
import json,sys,torch
from torch.nn.functional import normalize
BASE=Path('/kaggle/working/clip-rank');OUT=BASE/'splice-sbir-transfer'
@torch.inference_mode()
def main(role):
 torch.manual_seed(42);torch.set_num_threads(1)
 namespace={};exec((BASE/'export.py').read_text().split('\npt = ')[0],namespace)
 words=json.loads((OUT/'public-20931.json').read_text());assert len(words)==20931
 model=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cuda').eval()
 template='a drawing of a {}.' if role=='drawing' else 'a photo of the {}.'
 output=[]
 for first in range(0,len(words),256):
  seq=namespace['tokenizer']([template.format(w) for w in words[first:first+256]])['input_ids'];ids=torch.zeros(len(seq),77,device='cuda',dtype=torch.long)
  for i,row in enumerate(seq):ids[i,:len(row)]=torch.tensor(row,device='cuda')
  output.append(normalize(model.encode_text(ids).float(),dim=1).cpu())
 result=torch.cat(output);assert result.shape==(20931,512) and torch.isfinite(result).all()
 torch.save(result,OUT/f'full-{role}.pt');print(role,result.shape,flush=True)
if __name__=='__main__':main(sys.argv[1])

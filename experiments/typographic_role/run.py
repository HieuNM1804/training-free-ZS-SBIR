from pathlib import Path
import hashlib,json,os,sys
import torch
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'typographic-role-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from original_data import load_split
from caption_encoder import CaptionEncoder,digest
from rendered_words import render_and_encode
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

@torch.inference_mode()
def main():
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 cfg=json.loads((B/'config.json').read_text());deps=json.loads((Path(__file__).parent/'dependencies.json').read_text())
 for name in ['words.json','raw-text-bank.pt']:assert sha(B/name)==cfg['assets'][name]
 words=json.loads((B/'words.json').read_text());bank=torch.load(B/'raw-text-bank.pt',weights_only=True)
 ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
 model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
 assert digest(model)==cfg['clip_parameter_sha256'];encoder=CaptionEncoder(model)
 replay=encoder.encode(['a sketch of a '+word+'.' for word in words])
 replay_error=float((replay-bank['source']).abs().max());assert replay_error<1e-6,replay_error
 literal=encoder.encode(['a photo of the word '+word+' written in black letters on white paper.' for word in words])
 assert encoder.truncated==0
 rendered=render_and_encode(model,words,O)
 assert digest(model)==cfg['clip_parameter_sha256'] and all(p.grad is None for p in model.parameters());del model
 raw=dict(object_text=bank['source'],literal_text=literal,rendered=rendered,source_replay_error=replay_error,words=words,splits={})
 for split in ['sketchy_1','sketchy_2','tuberlin']:
  rp=P/'concept-roles-v1'/(split+'-evidence.pt');assert sha(rp)==deps['concept_roles'][split]
  role=torch.load(rp,weights_only=True);cache=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True)
  assert role['paths']==cache['paths']
  _,_,all_labels,_,_=load_split(split)
  raw['splits'][split]=dict(features=cache['native'],truth=role['truth'],labels=all_labels[role['indices']])
 torch.save(raw,O/'raw.pt')
 from role_statistics import analyze
 summary,results=analyze(raw);summary.update(id='typographic-role-v1',source_replay_error=replay_error,raw_sha256=sha(O/'raw.pt'))
 (O/'summary.json').write_text(json.dumps(summary,indent=2));torch.save(results,O/'evidence.pt');print('SUMMARY',json.dumps(summary),flush=True)

if __name__=='__main__':main()

import pathlib,json,time,torch,sys
from torch.nn.functional import normalize
from torch.nn import functional as F
from torchmetrics.functional.retrieval import retrieval_average_precision,retrieval_precision
from kd_eval import _retrieval_metrics
p=pathlib.Path('/kaggle/working/clip-rank')
def read(role):
 rows=[torch.load(p/f'{role}-{i}.pt',weights_only=True) for i in range(4)]
 names=sum([a[0] for a in rows],[]); order=sorted(range(len(names)),key=names.__getitem__)
 return [pathlib.Path(names[i]).parent.name for i in order],torch.cat([a[1] for a in rows])[order].cuda(),torch.cat([a[2] for a in rows])[order].cuda().float() if role=='sketch' else None
def neighbors(x):
 out=[]
 for i in range(0,len(x),512):
  a=x[i:i+512]@x.T
  a[torch.arange(len(a)),torch.arange(i,i+len(a))]=-torch.inf
  out.append(a.topk(256).indices[:,:64])
 return torch.cat(out)
def main(split):
 while not all((p/f'sketch-{i}.pt').exists() for i in range(4)):time.sleep(5)
 time.sleep(4)
 cat=json.loads((p/'classes.json').read_text())[split]
 yn,v,_=read('photo');sn,x,f=read('sketch')
 keep=[i for i,c in enumerate(yn) if c in cat];take=[i for i,c in enumerate(sn) if c in cat]
 v=v[keep];x=x[take];f=f[take];truth=torch.tensor([cat.index(sn[i]) for i in take]);labels=torch.tensor([cat.index(yn[i]) for i in keep])
 t=torch.load(p/'photo.pt').cuda();src=torch.load(p/'drawing.pt').cuda()
 model=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cuda').eval()
 tau=float(model.logit_scale.exp());del model
 def posterior(x,t):return (tau*(x@t.T)).softmax(1)
 bank=posterior(v,t); q=(posterior(x,src)+posterior(f,src))/2
 def invert(prob,t):
  a=t.double()-t.double().mean(0);u,s,vh=torch.linalg.svd(a,full_matrices=False);l=prob.double().log();l-=l.mean(1,keepdim=True)
  z=(((l@u)/s)@vh)/tau;return z,(l-z@(tau*a.T)).norm(dim=1)/l.norm(dim=1)
 z,res=invert(bank,t);_,mix=invert(q,src)
 n=neighbors(v);m=neighbors(normalize(z.float()));diff=(n.sort(1).values!=m.sort(1).values).any(1)
 result={'gallery':len(v),'queries':len(x),'max_l2':float((z-v).norm(dim=1).max()),'different_64_sets':int(diff.sum()),'median_sketch_residual':float(mix.median()),'photo_max_residual':float(res.max())}
 (p/f'geometry-{split}.json').write_text(json.dumps(result))
 # Encode a strict score order with distinct unit vectors for the original KD evaluator.
 k=200 if split=='sketchy_2' else len(v)
 levels=torch.linspace(.75,-.75,k); features=torch.stack((levels,(1-levels.square()).sqrt()),1); query=torch.tensor([[1.,0.]])
 for tag,b in [('semantic',bank),('rgb64',torch.cat([bank[r].double().mean(1).float() for r in n.split(96)])),('restored64',torch.cat([bank[r].double().mean(1).float() for r in m.split(96)]))]:
  rows=[]
  for i in range(0,len(q),192):
   rank=(q[i:i+192]@b.T.contiguous()).topk(k).indices.cpu()
   for j,ids in enumerate(rank):
    a,pr,*_=_retrieval_metrics(query,features,truth[i+j:i+j+1],labels[ids],split);rows.append(torch.stack((a,pr)))
  result[tag]=(100*torch.stack(rows).double().mean(0)).tolist()
  (p/f'geometry-{split}.json').write_text(json.dumps(result))
if __name__=='__main__':
 torch.set_num_threads(1)
 with torch.inference_mode():main(sys.argv[1])

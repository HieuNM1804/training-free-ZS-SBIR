import torch,json,pathlib
from geometry import read,p,normalize
names,x,f=read('sketch')
t=torch.load(p/'drawing.pt').cuda();m=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cuda').eval()
tau=float(m.logit_scale.detach().exp());del m
a=t.double()-t.double().mean(0);u,s,v=torch.linalg.svd(a,full_matrices=False)
def inverse(prob):
 l=prob.double().log();l-=l.mean(1,keepdim=True);return ((l@u)/s)@v/tau
out={}
for split,cs in json.loads((p/'classes.json').read_bytes()).items():
 ids=[i for i,n in enumerate(names) if n in cs]; xx=x[ids];ff=f[ids]
 pp=(tau*(xx@t.T)).softmax(1);pf=(tau*(ff@t.T)).softmax(1)
 avg=(xx+ff).double()/2
 def angles(z):
  val=torch.rad2deg(torch.acos((normalize(z)*normalize(avg)).sum(1).clamp(-1,1)))
  return [float(val.quantile(i)) for i in (.5,.95,1.)]
 out[split]={'queries':len(ids),'separate_angles_deg':angles((inverse(pp)+inverse(pf))/2),'mixture_angles_deg':angles(inverse((pp+pf)/2))}
print(json.dumps(out))

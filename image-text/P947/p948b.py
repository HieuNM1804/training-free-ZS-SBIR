import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
L=np.load('labels.npz');labs=t.from_numpy(L['p']);y=L['q'];idx=meta['idx'];assert len(labs)==N and len(idx)==len(y)
def evaluate(s,target):
 assert s.isfinite().all() and s.abs().max()<1.0001
 top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;hit=(labs[top]==target).float();ap=(hit*hit.cumsum(1)/t.arange(1,cut+1)).sum(1)/hit.sum(1).clamp_min(1)
 return t.stack([ap,hit[:,:200].mean(1),hit[:,0]])

sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
cap=np.load('p871.npz');assert sha('features871.bin')==str(cap['sha']) and np.array_equal(cap['y'],y)
V=np.memmap('features871.bin',mode='c',dtype='<f4').reshape(N+len(y),-1)[:,:3072];Q=V[N:];F=t.from_numpy(V[:N,2560:].copy()).cuda();H=t.empty(N,len(T),device='cuda')
for i in range(0,N,32):H[i:i+32]=post(F[i:i+32])



b=np.load('p934.npz');assert np.array_equal(b['idx'],idx);W=b['tops'][:,0].astype('int64');# Archived group vector from P302 for post-hoc evaluation only
import base64
group=np.unpackbits(np.frombuffer(base64.b64decode(['9KbAKYgNuyXuvoA5eUIrrqWcWWMVH7Dq1p7qeOiDKp7pn+HUlXV1IT8IX80t3mZ3StQlaFFlUdJs67Zdy3phoki3Vzk5gsqgHnD4gq1b20UIGTQvUgmNs49Go97MVsPsdKBknBAqb3sR2kDJ6l8mDFJpffvtSSEAa54auuQ0022of6zAefOYMNX6i9VWLTYnV76UL6sLcRE0T5sTZGkMoQfI0Cx1Yw9UElgJ/mqkgSUr6xkDA1E3m7CEIXK8kCxWaHWnJVVTfBh09vvGbiWO1TQopdfCgj49mJ1+imO4Eqafz10FGR1q9rwfTAUGF7oUSkJfulr1YxiKV4J4ZVTaDWceC8v2C4cA3onzDBox4eu1KUW4wdSMHYFEhoYklyejidblbeGEewVn+yha1kj6UmSYTb5EBpMC69GqrICPy2BCJLZySXuZfU9+RAWoq95CgwdvFf32oZgDCFwWe1Oc1fyAVY2ilAI6GTKB9jx4LmM+zCF/CWZyyvzyfvCS+JVp77PJZyKqKkexQVtgar4na4aUa2ZdHmAAfwVGJIS7bRcQbRFkaW9+mpBQpNsLbAPJktkISwmjTYMDD8Su3bBMVrcQoj2yL6OZ2/FlobNo6horzA8YXNL2SOKfWyiYOxgU/pxVsmHuZn/V3EsMyo+QW9tPthVl7JFS0ifFENneTkqgAcB39J6kqEAL+P9Cu0O/dolh4sw54wLatVX6SJVepKU5RjK/zg4Jl25it/wIz6pbqZRjQ+ikRNewJb8w4iItV9B//gfbycdhiMSAhfqexq1r9CAyzY+d7phL0HW0LbfxfF8F/lM0LIHJoGNzTJz16tXLp3jK4ws/SHyW0WNWyyIccsg5KNeiM8W050TDUZmUyuBICEuE7R7oV4SmK1B28xi/Li6BV/6ABdqMLSq9nwkzXif2Lqssm7cSdVvjS1nAXfgbRNcZ6snlE2ua/h41lXPu68fBjFSmBOXR6vt9f+kFLnrjJNjX10+7OXjukHCafEfN+ULB/fI3uUkY7Sq3P6y2PJuH1ZTcDZuvuZHbLLpYCon9Wt7pdP0lPbDbSYGbrChdZpABB0q4pJIZlpwf5O7Somcm31U5a15eJpp3hLUezfn1GlfRu0Ls0NqzaenkBqgdZeJeUuDnolno/EjJR16+n9tT/yhmCzLNx+IHBiwG8kJgb3fLNGyaL9semtRmLTId6lSARGEdU7ry8ZPmu20GtisdFrok+mi91DNQFWlICqyVTGbBj+vrCeCrcePHlGkg0KnYvBUNWB1ojLsCmqdEHLVvaMnl6m01wFn/WEBkrdWINWX+tPeqGNhvGjoJL8DiOH17C/093hVqrapkmYGCTpeg5F/NMCTmm9yQLvuzLqOU5QCBO92E0YttkwBECP/gz7PQ/Cys+lFSg2UojrACgNcbUw9LYEeD/zr2oOxNWkPUwacKyszhl0uxdMW/G65S33YaUYPBnqLEYXm1erEjA2a7dVc9Nb0cpBBzdOyykh6wZ4Z4L3xq06GLQ0hjVQe/s0oORn3nUB6iYZiLDviO+e8WeZlJaC4/2n/EgikMOYdMJ0i4KTh0k3Yz8ylhsTtKjXcGja+IQUAUdeunqAs8i0X/KgOtUPrbP74VVvpUIxhU021iknhKmABMde2q63uGuqBnPSVVXukqbnonv1jn6PIyFDLKoNLeUhZ++nplvIwm3uLdym/0TsTLqzffCo6a7FWAZ8FDQtNcZx+Oe91b/KEl2hOQ0TxSQkihkk1o3MQvvPDtzGInMXHf43uX5YvVNiozfilh5DoegGEb28Ovqj3BPkhjDRqxD7V9k5oT9nKok34kRiLGNRFvhNequeBHRqCwedLmZz0MAW/Eqktd5rQBbrcHDXm0TH6bJs7Z1oE+TiaHiqQkzJlHd8V7Az3LtkjvK4Eq+aup70eHsGJXwEnxESzKcRFj/0CzAn8cbeb/1I9ea6+WMfH933sbZslBZP0xC7OJfg3MqItNXOg4A8BJghv0C5h27wVLKSQ/MMArm/8l/9oiVYXS75y7P0F8E/Sh2Qr/D3ahcGvbO8zc2aQaTfrhb1WqIBFIUjMdYppY67Vta5AE5fELyVJMnQ7qgtrITxUrmxItj2gWs9jSdSLaA32G6rkmxUJrZrWPccyfVP0duXn/rX/Sb6UW+4C8AVNA7CSLxoRCaJxROTm1t8/GUuypGzsx5e3BVYmXhgZ+fLPfYaDrM358AfCVq2WX3+yO3dWwPLO9Ebxu3VvU2o3ez2MmBwFyCb8qZDS5w1hEr3xoT7QLJvupdtsifjBTR7mA9ZW9oJgklEEvq3+JR7X3nluzvGWZ1qG+yRvkpmWJMW1guE1WqQ6Uy7wFLQ+9g5idt//r0+u/ZvVOLghYYNPAiUmz9rHyYMDLLospOlNlwqQL/ff1tKAZOtKaXEqAj3qN1IuwgkS9Yw1fgEwylpY2joPUL2Flr6u2xvZ6aHJ+a/m1pFPs4qqPXWe1JkLq2nNwCo4Zq3py/Vqc4HkN1GBobBZY28KJqK+ptOSOb7NMWjbOBC6ylPCU9jKM31imPGlRvPLMT4iEhL45AJPg7n/B164rdjcqHo21w8jcTCyXN9vJz+Ui9+6yZKGNi44/o2IsXXEkBSrhXe2ba3n/0q8KQ380GENRkFjsQ2ONTdsnynbbJYbg8gEoUNMHQiylIVYTeU4763nOhceI4tGSUsmJt+8kwyA/bm0wm8apk1s48L5fs2r122NDC0pR4UzkkmyrXry2irgEEpiXiHjH1tyjDdxCCxAbp3CTVNDko1htoVs1k6RaNYUPh4hfv9Y6SePPhuNPU+SA/S4NYMK8vtJM+2uADegxg1KgWN7Z5081TzT9kTA=', 'qh5ieSLDe2H2YdVJGlwbbdKCtPJI0G9aZcEQbduagBuIe87UPkeXA7d135tHtgMTO/7SSLMhC1cGNoYvLN77rgy/fdn9xYnc8DzMKjiLWmR3fgNlArcFTiqKD8zt99KUiFORl08wHoWu9pUBDOpWiwlIkkihUn7DIsZktIze4W7zAPEXXpMNIqmyiLBco3Qd44FP6SCZFpzZPJgqNxgxsiBymozqOi9tPlhoOwzSUv5MnIokcE/iQg6Pd3dpj/9+AJNXMdQ9FkX0rHdtOU6jUBcLu5Id5CObxQqSHDjdQ6/yWqcJYPngwcqmTXk0CG5oMXFiT2jVK1iFp7s7Pbdv4ii3j/qqdmycW1Yht3zEsoBSxu0jE1oEvEuSr0TRb/s0gmrkuJS5lNiBSL2T2acQKZFZz+y8mkkPm0aZL4sohsfUl3rPI1R7XxXLlnLjQF8f1YE39teefJvMG7oYnlhDYCCZ6a6LG2N8PXUS4mABB1Z+3l+9ImI7buEsmEGeQ96qLwBNYN6g/cqKsvs7W2QVOMk7z5UM4VFn7l1aRua5UxiHG6iExPF9EfvTrxzIkHqLj7dwrrsPSJKIG+ASEvaDQhHGfMvKswONw0q95d2AhHINwskmKM2x0lbY6R1ijmmPX+l6+U4AQIj10XdI637RdBH80dehp8XCuq+sI65Oio9VVz7yQ/NjLbY7uFbVJIRd4BtQ+Z+kvUeMbERb//MrjP/E9d5XGbZWnNOCps2U95sPZ8biL6KUa7TavgV/w6h+DPxJ/o2+RcwZ00rX5oJnt3yonTAhApItIQdTNNnyD3ie4WWpGzRosCkl7EvedZvs+e3fhzU2vgDrIgBL3GrRXoaSnXYTuJWubXAGvKEAL2vwMxyEw4h9ybzTkzKFcCeiqzqkx0J6QxAeKffX180B3qi4uyhBPurRyC3wWRqujl6qPEaU6aoZyrpU+NQhH0zIdzdNIe0q80qdRvfXcHiT1FvSY3gn1kgq3liiS2ZKfjgeZLKiPqrBY4CpOJWXeVuUHW/+zI5jNsaL0XQMjB+Wc/zcPOfeu3H2AUOpqlfKvnbFZrN7LveB0YVVNndO4p9WIRqxHXUOt0wBQC9VtQ30FQmeEMqLZ4FxQAIAE/yPajDcw3yMR4kb5dyw9UoUDQye4KCN+uvdd6kWxCDumHG/fw71v4BRBIH3IIyj+B8qH0pJuXGURuQjL0x7EO5AwjumeEHY87pqeLQ/xt6Eom9LJHV7iPGRiZEyVv5t4YeeGLHZKo0jNGzMYb/qiZ9Io0k2vB7VqQgdHJgatv1n7MTQX7W3iQwDGHNMkusBMFIQyQTMR+VQ06R21DnrDBNenIHAIONfTxRyORab/9RnX6S1lD18iq70AcZxrabKRzLgnWEAyOmYVfb3DG1A7v5ArrnWDMT2Vz6Dx9DUZIFMB3PYsa8BluqYvFUcrPbcC7JQvFVGZtqnbB5trv21tQtVp6m0DIMyxEX3DVFrBFUL/NRq5HUowa/W2kDrNgCYr9uc3A1hmMqs0GGV61ZClufVpVql2cqHc0V1Db0/TvfP7+4+if4DLpnoXG4I1rBaLteFiIUiFJMdrzf9EZtR6pB/Dr1bNubifPecqtuZeiR7GnMGjTBIO+xytFkc8hAzW37YapSLSjA0DMHUdoHs6ndX5xUc7C1gTgz0cPFm5k+9R7mAr/bPfNX1m/RCaacPWsX3VMU/zwmmFTA8XNhy3kREKFshB09uJ4JPVedVdL/9C1+LS+IJE0Qf3VPiHgm/KmQ0ucNYRK98aE+0Cyb7qXbbIn4wU0e5gPWVvaCYJJRBL6t/iUe1955bs7xlmdahvskb5KZliTFtYLhNVqkOlMu8BS0PvYOYt9vJz+Ui9+6yZKGNi44/o2IsXXEkBSrhXe2ba3n/0q8KQ380GENRkFjsQ2ONTdsnynbbJYbg8gEoUNMHQiylIVYTeU4763nOhceI4tGSUsmJt+8kwyA/bm0wm8apk1s48L5fs2r122NDC0pR4Y9KDPOPKsqIL6bD6Ueb7FkpgQiXUXby3iip8zuQ/xDU9xyr+ShKgoehsKZlwWJH8tVPMXkQpX/S4x6Y6WXeI8as'][k]),dtype=np.uint8))[:N].astype(int)
seen={};cross=0
for i,u in enumerate(H.cpu().numpy()):
 key=hashlib.sha256(u.tobytes()).digest();cross+=int(seen.setdefault(key,group[i])!=group[i])
print('partition',len(group),group.sum(),len(seen),cross,flush=True)
A=[];test=[];errs=[];inv=[];dd6=[]
for i,x in enumerate(Q):
 q=t.from_numpy(x).view(6,512).cuda();d6=post(q)[5];logits=q[[5,3]]@T.T;d=(90*logits).softmax(1)[0];w=t.from_numpy(W[i]).cuda();h=w.view(-1,2);s=d@H.T
 assert t.equal(logits.topk(32).indices[0],w) and (d[w][:-1]>=d[w][1:]).all()
 errs.append(float((d-d6).abs().max()));inv.append(int((d6[w][:-1]<d6[w][1:]).sum()));dd6.append(float(evaluate((d6@H.T)[None].cpu(),int(y[i]))[0,0]))
 l=H[:,h[:,0]].T;r=H[:,h[:,1]].T;g=d[h];z=t.cat([s[None],s[None]+(l-r)*g[:,1:],s[None]+(r-l)*g[:,:1]]).cpu().clamp(0.,1.)
 row=[]
 for side in (0,1):
  keep=group==side;lab=labs[keep];zz=z[:,keep];n=200 if k else len(lab);order=((zz+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(n).indices;h=(lab[order]==int(y[i])).float();ap=(h.cumsum(1)*h/t.arange(1,n+1)).sum(1)/h.sum(1).clamp_min(1);row.append(ap.numpy())
  if i in (0,len(Q)-1):
   kd=metrics.evaluate_batch([(v0,int(y[i]))for v0 in zz],lab,200 if k else 0,200 if k else 100);test.append(float(abs(kd[:,0]-ap).max()))
 A.append(row)
assert max(test)<2e-5
np.savez_compressed('p948b.npz',cross=cross,unique=len(seen),group=group,code=sha(__file__),ref=sha('p947b.npz'),cache=str(cap['sha']),idx=idx,y=y,W=W.astype('uint16'),A=A,err=test);print('done')

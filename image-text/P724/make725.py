from pathlib import Path
s=Path('p724.py').read_text();i=s.index(' w=t.stack');j=s.index(' return F.normalize',i)
s=s[:i]+''' # Each consecutive group of 13 shares the same block 11 CLS.
 key0=F.linear(z[:,0],wk).view(n,12,64);v0=F.linear(z[:,0],wv).view(n,12,64)
 l0=(q*key0).sum(-1)/8
 s=(l0-natural.logsumexp(-1)).sigmoid().unsqueeze(-1)
 R=(natural.softmax(-1).unsqueeze(-2)@vs).squeeze(-2)
 def repeat0(tensor):return tensor[::13].repeat_interleave(13,dim=0)
 def mix(u,v):return t.lerp(u,v0,v).flatten(1)
 tab=t.stack([mix(R,s),mix(R,repeat0(s)),mix(repeat0(R),s)],1)
 h=x[:,None,0]+a.out_proj(tab+bv)
 checks.append(((h[:,0]-y[:,0]).norm(dim=-1)/y[:,0].norm(dim=-1)).max())
'''+s[j:];s=s.replace('O[8*offset:8*offset+len(x)]','O[8*offset:8*offset+len(x),2:3]').replace('p724.npz','p725.npz')
Path('p725.py').write_text(s)

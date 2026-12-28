from data236 import *
def choose(k):
 names,y,x,h,v,ids,top=read(k);w=words();out=[];empty=x[:,:,4]==0
 for j in [10,14]:
  for tag,mask in [('Cứu được',empty[:,6]&~empty[:,j]),('Mới hỏng',~empty[:,6]&empty[:,j]),('Vẫn trống',empty[:,6:17].all(1))]:
   ix=np.flatnonzero(mask)
   if not len(ix)or (j==14 and tag=='Vẫn trống'):continue
   delta=x[ix,j,2]-x[ix,6,2];i=int(ix[np.argmin(abs(delta-np.median(delta)))]);words3=lambda col:[w[t] for t in ids[i,col-6,:3]]
   out.append(dict(i=i,ref=6,alt=j,a=int(x[i,6,4]),b=int(x[i,j,4]),tag=tag,label=names[y[i]],nt=len(ix),before=words3(6),after=words3(j),ap=[round(100*x[i,m,2],2)for m in [6,j]]))
 return out
if __name__=='__main__':
 choices=[choose(k)for k in (0,1)];(R/'choices.json').write_text(json.dumps(choices,ensure_ascii=False,indent=1),'utf-8');src='choices='+json.dumps(choices,ensure_ascii=True)+'\n'+(C/'evalimages.py').read_text('utf-8-sig');print(remote(f"pr236=sp.run([sys.executable,'-Bc',{src!r}],cwd='/kaggle/working/cause236b',capture_output=True,text=True);print(pr236.returncode,pr236.stderr[-700:])"))
 for k in (0,1):
  p=R/str(k)/'inspection.json';get(paths[k]+'/inspection.json',p);l=json.loads(p.read_text());assert len(l)==len(choices[k]);print([(a['label'],a['a'],a['b']) for a in l]);assert all(a['images'][0][0]==a['label']for a in l)

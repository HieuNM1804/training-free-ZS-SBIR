from report import *
s=(C/'evalimages.py').read_text('utf-8-sig').split(' case=[]')[0]+''' out=[]
 for pair in flips:
  m=pair[k];i=m['i'];ph=photos[m['photo']];q=queries[i]
  assert ph.parent.name==m['top'] and q.parent.name==m['label']
  out.append([item(q),item(ph)])
 (d/'flips.json').write_text(json.dumps(out))
'''
(C/'flipimages.py').write_text(s,'utf8');f=readj(R/'flip.json');s='flips='+repr(f)+'\n'+s
print(remote(f"pr236=sp.run([sys.executable,'-Bc',{s!r}],cwd='/kaggle/working/cause236b',capture_output=True,text=True);print(pr236.returncode,pr236.stderr[-450:])"))
for k in range(2):get(paths[k]+'/flips.json',R/str(k)/'flips.json')
a,b=[readj(R/str(k)/'flips.json') for k in range(2)];assert all(u[0]==v[0]for u,v in zip(a,b))
print('Matched',[(x[0][0],x[1][0],y[1][0])for x,y in zip(a,b)])

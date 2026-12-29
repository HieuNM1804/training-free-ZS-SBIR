from pathlib import Path
s=Path('p852.py').read_text()
a="idx,y=(f['idx'],f['y']);"
assert a in s
b="""
 def src(i):return paths[i].parent.name,paths[i].stem.rsplit('-',1)[0]
 groups={src(j):i for i,j in enumerate(f['idx'])};omit=set(f['idx']);assert len(groups)==len(omit)
 idx=[i for i in range(len(paths)) if src(i) in groups and i not in omit];grp=[groups[src(i)] for i in idx];y=f['y'][grp];assert len(idx)==[7023,6374][k] and not set(idx).intersection(meta['idx']);"""
s=s.replace(a,b).replace('idx=idx,y=y,ap=aps','idx=idx,grp=grp,y=y,ap=aps');assert 'grp=grp' in s
compile(s,'p853.py','exec');Path('p853.py').write_text(s)

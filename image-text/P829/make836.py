from pathlib import Path
s=Path('p834.py').read_text();a=s.index('    for prob in');b=s.index('    val=metrics',a)
s=s[:a]+'''    hits=[]
    for prob in [impute(u,x,A)[1],u.clone()]:
     prob[O]=-1e9;L=prob.topk(32).indices;L=L[t.isin(L,J)];sizes.append(len(L));rows.append(copy(L));hits.append(L)
    n=min(sizes);matched=[v[:n][r[v[:n]].argsort(descending=True,stable=True)]for v in hits];rows.extend(copy(v)for v in matched)
    delta=[r[v]-q[v] for v in matched];avg=(delta[0]+delta[1])*.5
    for v in matched:
     tmp=q.clone();tmp[v]+=avg;rows.append((G@tmp).cpu())
    sizes.extend([float(d.sum()) for d in delta]);sizes.extend([int(t.isin(matched[0],matched[1]).sum()),float(avg.abs().sum()),int((avg<0).sum())])
'''+s[b:];s=s.replace('p834.npz','p836.npz');compile(s,'p836.py','exec');Path('p836.py').write_text(s)

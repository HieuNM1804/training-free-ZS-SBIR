"""Evaluator-side audit of saved AP values. Never imported by the retriever."""
from pathlib import Path
import numpy as np, ast, csv, hashlib, json, sys
root=Path(__file__).resolve().parent
out=root/('sq_go08b' if len(sys.argv)==1 else sys.argv[1])
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
pre=json.loads((root/'pre.json').read_bytes())
for f,h in pre.items():assert sha(f)==h, f
s=json.loads((out/'summary.json').read_bytes());a=json.loads((out/'audit.json').read_bytes())
assert a['rejected_two'] and all(x['passed'] for x in a['modes'].values())
assert sha(out/'paired.npz')==s['paired_sha256'] and sha(out/'audit.json')==s['audit_sha256']
assert all(pre[k]==v for k,v in s['code_sha256'].items())
z=np.load(out/'paired.npz',allow_pickle=False); names=z['classes'];c=z['class_ids'];m=list(z['modes']);ids=z['sketches']
assert len(set(x.rsplit('-',1)[0] for x in ids))==len(ids)==1000
assert len(names)==25 and len(m)==49 and s['worker']['photos']==17100
assert all(np.isfinite(z[k]).all() for k in s['fields'])
assert np.array_equal(z['entered200']-z['left200'],z['hits200']-z['hits200'][:,[0]+[1+16*(j//16) for j in range(48)]])
suff=ast.literal_eval(next(n.value for n in ast.parse(Path('experiments/one_sketch/menu.py').read_bytes()).body if isinstance(n,ast.Assign) and n.targets[0].id=='SUFFIX'))
def desc(k):
    b,q,p=m[k].split(':')
    return dict(baseline=b,pair=q+':'+p,sketch='a drawing of a {word}'+suff[q][0],photo='a photo of the {word}'+suff[p][0])
def save(file,rows):
    with (out/file).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
idx=np.stack([np.flatnonzero(c==i) for i in range(25)])
assert idx.shape==(25,40)
D=np.stack([z[key].astype(float)*(1 if key.endswith('200') and key!='ap200' else 100) for key in s['fields']],axis=2)[idx]
A=D.mean(1);T=D[:,:20].mean(1);V=D[:,20:].mean(1);g=A.mean(0)
for j,mode in enumerate(m):
    assert np.allclose(g[j,0],100*s['results'][mode]['means']['ap_all'],atol=.0002)
    for i,name in enumerate(names):assert abs(A[i,j,0]-100*s['results'][mode]['class_means'][name][0])<.0002
rng=np.random.default_rng(42);draw=rng.integers(25,size=(10000,25))
def interval(d):return [round(float(t),6) for t in np.quantile(d[draw].mean(1),[.025,.975])]
grids=[];wins=[];fixed=[];result={};I=np.arange(25)
for lo in (1,17,33):
    b=m[lo].split(':')[0];ks=np.arange(lo,lo+16);v=V[:,lo,0]
    opt=lo+np.argmax(A[:,ks,0],1);tune=lo+np.argmax(T[:,ks,0],1);best=lo+np.argmax(g[ks,0]);shared=lo+np.argmax(T[:,ks,0].mean(0))
    for k in ks:
        fixed.append(dict(**desc(k),**dict(zip(s['fields'],g[k])),delta=g[k,0]-g[lo,0]))
        for i,name in enumerate(names):
            grids.append(dict(category=name,**desc(k),**dict(zip(s['fields'],A[i,k])),select=T[i,k,0],check=V[i,k,0]))
    for i,name in enumerate(names):
        k=opt[i];l=tune[i];runner=lo+np.argsort(-A[i,ks,0],kind='stable')[1]
        wins.append(dict(category=name,**desc(k),ap40=A[i,k,0],base40=A[i,lo,0],gain40=A[i,k,0]-A[i,lo,0],second=desc(runner)['pair'],margin=A[i,k,0]-A[i,runner,0],choice20=desc(l)['pair'],select20=T[i,l,0],check20=V[i,l,0],default_check=v[i],gain_check=V[i,l,0]-v[i],check_sketch=desc(l)['sketch'],check_photo=desc(l)['photo']))
    gain=V[I,tune,0]-v
    res=dict(base=g[lo,0],best=m[best],best_ap=g[best,0],oracle=A[I,opt,0].mean(),choice_ap=V[I,tune,0].mean(),check_base=v.mean(),gain=gain.mean(),ci=interval(gain),positive=int((gain>0).sum()),stable=int((tune==lo+V[:,ks,0].argmax(1)).sum()),shared=m[shared],shared_ap=V[:,shared,0].mean(),vs_shared_ci=interval(V[I,tune,0]-V[:,shared,0]))
    result[b]=res
    for k,ref,tag in [(5,0,'shape'),(5,10,'vs_plain'),(4,0,'sketch_only'),(1,0,'photo_only'),(15,0,'style'),(best-lo,0,'posthoc')]:
        d=A[:,lo+k]-A[:,lo+ref];res[tag]=dict(ap_delta=d[:,0].mean(),interval=interval(d[:,0]),hits_delta=d[:,3].mean(),hits_ci=interval(d[:,3]),positive=int((d[:,0]>0).sum()))
save('class_winners.csv',wins);save('all_pairs_by_class.csv',grids);save('fixed.csv',fixed)
(out/'statistics.json').write_text(json.dumps(result,indent=2),encoding='utf8')
print('verified',len(wins),len(grids),len(fixed),s['seconds']);print(json.dumps(result,indent=2))
lines=['# B1, z, Z — prompt tốt nhất từng lớp trên Sketchy Ext-1', '', '40 sketch thuộc 40 ảnh nguồn mỗi lớp × 25 lớp, gallery 17.100 ảnh. AP tính theo % trên toàn gallery. Cột cuối mỗi ô là mức tăng so với prompt gốc, theo điểm phần trăm. Chọn theo nhãn ở bộ chấm chỉ để phân tích. Không dùng bảng này để suy luận SBIR.', '', 'Cặp viết theo thứ tự **sketch : photo**. Bắt đầu bằng `a drawing of a {word}` và `a photo of the {word}`, rồi thêm hậu tố dưới đây. `{word}` chạy trên toàn bộ từ điển tương ứng, không thay bằng nhãn lớp.', '']
for key,(suffix,_) in suff.items():lines.append(f'- `{key}` → `{suffix}`')
for check in (False,True):
    title='Chọn theo 20 sketch đầu, chấm 20 sketch còn lại' if check else 'Cao nhất trong 16 cặp khi chấm trên cả 40 sketch (oracle)'
    lines.extend(['','## '+title,'','| Lớp | B1 | z | Z |','|---|---|---|---|'])
    for i,name in enumerate(names):
        cells=[]
        for w in wins[i::25]:
            assert w['category']==name
            pair,ap,delta=(w['choice20'],w['check20'],w['gain_check']) if check else (w['pair'],w['ap40'],w['gain40'])
            cells.append(f'{pair} · {ap:.2f} ({delta:+.2f})')
        lines.append('| '+name+' | '+' | '.join(cells)+' |')
lines.extend(['','B1: 601 từ Open Images, k=601, β=30. z: 601 từ và 32.520 mục CLIP còn lại, mỗi nhóm nhận một nửa tổng trọng số. Z: 32.875 mục CLIP. Cùng CLIP ViT-B/32 đóng băng. Tất cả phép chọn theo lớp đều làm sau khi chấm.', '', 'Tệp `class_winners.csv` có hai prompt đầy đủ, cặp đứng nhì, khoảng cách và kết quả 20/20. `all_pairs_by_class.csv` chứa cả 1.200 hàng. `fixed.csv` có kết quả chung từng cặp. `statistics.json` có CI bootstrap theo lớp.'])
(out/'best.md').write_text(chr(10).join(lines),encoding='utf8')

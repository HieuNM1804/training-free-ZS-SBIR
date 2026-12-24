from report import *
from path_pairs import BASES
meta,z=load();bs=Bootstrap(z['class_ids']);stats=lambda x:bs.ci(bs.total(x));o={}
for h,k in enumerate(BASES):
 t=z['path_data'][:,h];w=t[:,k,0];den=bs.total(w);d=t[:,3]-t[:,4];key=MODES[k];r=o[key]={}
 for l,scale in [(1,'raw'),(5,'standard')]:
  margin=d[:,l]-d[:,l+1];ordinary=d[:,l+2]-d[:,l+3]
  for suffix,col in [('margin',margin),('positive',d[:,l]),('negative',d[:,l+1]),('excess',margin-ordinary)]:r[scale+'_'+suffix]=bs.ci(bs.total(col),den)
 for col,n in [(9,'recovered'),(10,'lost'),(11,'shared')]:r[n]=stats(100*d[:,col])
 np.testing.assert_allclose(d[:,9]-d[:,10]+d[:,11],z['ap_all'][:,3].astype(float)-z['ap_all'][:,4],rtol=0,atol=1.e-6)
 print(key,[(l,round(x['mean'],6),[round(u,6) for u in x['ci95']]) for l,x in r.items() if l in ['raw_margin','standard_margin','raw_excess','recovered','lost','shared']])
write('same_errors_posthoc.json',o)
lines=['','## P01 trừ Psham trên cùng bộ ba bị xếp sai','', 'Phân tích bổ sung trên Ext‑1. Cố định bộ ba bằng thứ tự KD của từng mốc. Mỗi bộ ba nhận trọng số 1/(R r) tại hạng r của ảnh đúng theo mốc đó. Biên là cosine ảnh đúng trừ cosine ảnh sai. Chuẩn hóa theo độ lệch chuẩn của điểm từng truy vấn chỉ để chẩn đoán sau chấm. Không đưa vào suy luận.','','|Mốc xác định lỗi|Δ biên [CI95]|Δ biên chuẩn hóa [CI95]|Δ điểm AP lấy lại [CI95]|Δ điểm AP mất mới [CI95]|','|---|---:|---:|---:|---:|']
def fmt(a):return f"{a['mean']:+.5f} [{a['ci95'][0]:+.5f}, {a['ci95'][1]:+.5f}]"
for k,x in o.items():lines.append('|'+k+'|'+'|'.join(fmt(x[n]) for n in ['raw_margin','standard_margin','recovered','lost'])+'|')
lines+=['','[Số liệu](same_errors_posthoc.json) · Mã `same_errors.py`. Ba tập bộ ba phụ thuộc nhau. Chỉ mốc FP được dùng khi phân rã cùng số cặp.']
p=D/'README.md'
if 'same_errors_posthoc.json' not in p.read_text('utf8'):
 with p.open('a',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')

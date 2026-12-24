from report import *
meta,z=load();b=Bootstrap(z['class_ids']);t=z['path_data'][:,0];x=read(D/'rank_price_posthoc.json');m={}
for j in [2,3,4,6,8,9]:
    v=t[:,j];f,h,r,n=[b.total(v[:,k]) for k in [12,13,9,10]]
    vals=[b.draws@u for u in (f,h,r,n)]
    assert min(q.min() for q in vals)>0
    ff,hh,rr,nn=vals
    k=MODES[j];m[k]=nn*ff/(hh*rr)
    assert abs(n.sum()*f.sum()/h.sum()/r.sum()-x[k]['cost_per_break_over_credit_per_fix'])<1.e-10
ci=lambda q:np.percentile(q,[2.5,97.5]).tolist()
obj={k:ci(q) for k,q in m.items()};obj['paired_Padd_minus_P01']=ci(m['Padd']-m['P01']);write('cost_bounds_posthoc.json',obj);print(obj)
p=D/'README.md'
if 'rank_price_posthoc' not in p.read_text('utf8'):
    rows=['','## Chẩn đoán bổ sung theo hạng của ảnh đúng trong FP','', 'Với R ảnh đúng, một cặp được sửa lấy lại 1/(R r_cũ), một cặp hỏng mất 1/(R r_mới). Tỷ số dưới đây chia chi phí trung bình mỗi cặp hỏng cho lợi ích trung bình mỗi cặp sửa. Khoảng 95% lấy lại mẫu 25 lớp với cùng chỉ số ở cả bốn tổng. Đây là phân tích hậu nghiệm chỉ trên Ext‑1.','','|So FP|Sửa trừ hỏng, hạng 1–200|201–1.000|Sau 1.000|Tỷ số [CI95]|','|---|---:|---:|---:|---:|']
    for k,v in x.items():
        a=[int(v[l]['fixed']-v[l]['broken']) for l in ['1_200','201_1000','1001_end']];lo,hi=obj[k];rows.append(f"|{k}|{a[0]}|{a[1]}|{a[2]}|{v['cost_per_break_over_credit_per_fix']:.3f} [{lo:.3f}, {hi:.3f}]|")
    rows+=['','Padd lấy lại 4,158 điểm AP, mất 3,628 do lỗi mới và mất thêm 0,289 do thay trọng số của lỗi chung. 938 trên 7.819 sketch có nhiều cặp sửa hơn hỏng vẫn giảm AP. Gộp theo hạng cũ có thiên lệch cơ hội đảo cặp. Không suy ra lỗi do nền hay cấu trúc nét từ riêng bảng này. Cần so đường truyền attention ở cùng mức cơ hội trước khi thiết kế tiếp. [Số liệu](rank_price_posthoc.json) · [Khoảng ghép](cost_bounds_posthoc.json).']
    with p.open('a',encoding='utf8') as f:f.write('\n'.join(rows)+'\n')

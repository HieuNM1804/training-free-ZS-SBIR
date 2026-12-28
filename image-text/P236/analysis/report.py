from data236 import *
from html import escape as esc
import zipfile
fmt=lambda x:f'{x:.2f}'.replace('.',',')
ci=lambda x:f'{fmt(x[0])} [{fmt(x[1])} … {fmt(x[2])}]'
readj=lambda p:json.loads(p.read_text('utf8'))
def table(headers,rows):
 return '<div class=scroll><table><thead><tr>'+''.join('<th>'+t+'</th>' for t in headers.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(t)+'</td>'for t in r)+'</tr>'for r in rows)+'</tbody></table></div>'
def graph(rows):
 bound=max(2,max(abs(e)for _,z in rows for e in z[:3]))*1.03
 pos=lambda v:50*(1+v/bound)
 body=''
 for name,z in rows:
  a,b,c=z[:3];clr='#087267' if b>0 else '#b94720' if c<0 else '#536477'
  body+=f'<div class=row><span>{name}</span><div class=plot><b style="left:{pos(b)}%;width:{pos(c)-pos(b)}%;background:{clr}"></b><i style="left:{pos(a)}%;background:{clr}"></i></div><span>{ci(z)}</span></div>'
 return '<div class=graph>'+body+'</div>'
def cases(items):
 out=''
 for e in items:
  name='Bỏ CLS' if e['alt']==10 else 'Đổi từ thành sketch'
  fig=''.join(f'<figure><img width=224 height=224 src="data:image/png;base64,{b}" alt="{esc(l)}"><figcaption>{title} · <strong>{esc(l)}</strong></figcaption></figure>'for (l,b),title in zip(e['images'],['Truy vấn','Top 1 gốc','Top 1 sau']))
  out+=f'''<article><h4>{name} · {e['tag']} · q{e['i']} <small>trong {e['nt']} trường hợp</small></h4><div class=pics>{fig}</div><p>Số đúng trong 200 ảnh <strong>{e['a']} → {e['b']}</strong> &nbsp; AP@200 <strong>{fmt(e['ap'][0])} → {fmt(e['ap'][1])}</strong><br>Ba từ đầu &nbsp; {esc(' / '.join(e['before']))} → {esc(' / '.join(e['after']))}</p></article>'''
 return out
def section(k):
 p=R/str(k);z=readj(p/'summary.json');m=z['modes'];a=readj(p/'paired.json');l=readj(p/'link.json');s=readj(R/'linear'/str(k)/'summary.json');h=z['change']['dot'];n=z['n'];y=m['DRoute'];q=readj(p/'inspection.json');w=a['within'];d=l['empty']['dot'];b=l['cross']['dot'];u=readj(p/'done.json')
 title='mAP toàn bộ' if not k else 'mAP@200'
 out=f'''<section id="e{k+1}"><h2>Sketchy Ext-{k+1}</h2><p>{n:,} sketch · {u['n']:,} photo · {len(z['names'])} lớp · Chỉ số chính là {title}.</p><h3>1 &nbsp; Cùng một từ dẫn cho hai phía</h3><p>Đếm tên nguyên văn trong 10 từ đầu trên {z['nname']:,} cặp. Mỗi sketch ghép với photo nguồn của nó. Các lớp {', '.join(z['unknown'])} thiếu token đơn nên chỉ tham gia chấm truy hồi.</p>'''
 out+=table('Từ dẫn|Sketch %|Photo nguồn %|Photo trừ sketch · điểm %',[[key,fmt(t['q']),fmt(t['p']),ci(t['gap'])]for key,t in a['prompts'].items()]);out+=f'''<p>Với {a['sources']:,} ảnh nguồn có cả bản vẽ trúng và trượt tên theo drawing, tính chênh AP@200 trúng trừ trượt trên từng ảnh rồi trung bình theo ảnh nguồn. Nhóm được xác định bằng chính đầu đọc từ nên đây là liên hệ mô tả.</p>'''+graph([(i,w[i])for i in ['CLIP','VRoute','DRoute','CRoute']])
 out+='<h3>2 &nbsp; Can thiệp chỉ ở sketch</h3><p>Chênh mAP@200 so với Route tương ứng. Đường dọc là 0. Thanh ngang là khoảng 95% theo lớp.</p>'+graph([(name,m[i]['d200'])for i,name in [('Dsketch','Đổi sang sketch'),('Dphoto','Đổi sang photo'),('DnoCLS','Bỏ CLS'),('DnoMLP','Bỏ MLP'),('DnoBias','Bỏ bias'),('Dpatch','Chỉ patch'),('Vpatch','Patch, thuần ảnh')]])
 out+=table('Bỏ thành phần|Thuần ảnh|Qua từ · dot|Chênh hai hiệu ứng',[[i,ci(t['v']),ci(t['text']),ci(t['interaction'])]for i,t in b.items()]);out+='<p>Hiệu ứng trung bình của việc bỏ từng thành phần trên bốn cấu hình còn lại, tính theo chỉ số chính qua dot.</p>'+graph(list(h['effect'].items()))
 out+=f'''<h3>3 &nbsp; Cùng thứ tự từ, khác trọng số</h3><p>S là softmax với hệ số 100. L lấy logit trừ trung bình từ vựng và đổi độ dài về chuẩn của S cho từng ảnh. L có giá trị âm. Thứ tự từ giữ nguyên về toán học. Đổi L cùng lúc thay đổi độ tập trung và hình học, nên đây là phép thử độ nhạy. Ký tự đầu sau D hoặc C là sketch, ký tự kế là photo.</p>'''
 out+=table('Cấu hình|mAP chính|mAP@200|Δ@200 so với SS|Trống|0 → ≥100|≥100 → 0',[[i,fmt(t['primary']),fmt(t['ap']),ci(t['diff']),t['empty'],t['rescue'],t['breaks']]for i,t in s.items()]);out+=f'''<p>So sánh đầu ra gốc. Dot trừ cosine đạt {ci(l['norm'])} điểm mAP@200. Dùng dot có {l['blank_dot_only']} truy vấn mới trống và {l['blank_cos_only']} truy vấn thoát trống. Với sketch cố định, chuẩn của photo là thừa số duy nhất thay đổi theo ứng viên giữa hai cách xếp hạng.</p>'''
 out+=f'''<h3>4 &nbsp; Khi không có ảnh đúng trong 200 kết quả</h3><p>Trong {y['empty']} truy vấn trống qua dot, có {d['vroute']} truy vấn đạt ít nhất 100 ảnh đúng nếu dùng Route thuần ảnh. Có {d['persistent']} truy vấn trống ở cả 11 cách đọc qua dot. Bảng phân bổ phần thiếu so với AP@200 lý tưởng nhóm theo tên và số đúng của Route thuần ảnh. Mốc 100 chỉ để mô tả.</p>'''
 out+=table('Tên trong top 10 · số đúng thuần ảnh|Số sketch|AP@200 dot|Trống|% thiếu hụt',[[{'hit':'Trúng','miss':'Trượt','other':'Thiếu token'}[i.split('_')[0]]+(' · ≥100' if i.endswith('strong')else ' · <100'),t['n'],fmt(t['ap']),t['blank'],fmt(t['share'])]for i,t in l['loss']['dot'].items()]);out+='<h3>5 &nbsp; Ví dụ từ kết quả chấm</h3><p>Chọn gần trung vị ΔAP@200 mỗi nhóm. Cứu được chỉ yêu cầu có ít nhất một ảnh đúng. Vẫn trống tính trên toàn bộ 11 cách đọc dot. Ảnh minh họa dùng RGB 224 × 224 đúng đầu vào.</p>'+cases(q)
 out+='<details><summary>Bảng đầy đủ 28 đối chứng</summary><p>V là thuần ảnh, D là dot và C là cosine qua từ. Mỗi cột Δ so với Route cùng đường đọc, riêng CLIP so với chính nó. Trống là không có ảnh đúng trong 200 ảnh đầu. Xem các phép bỏ từng thành phần ở bảng trên.</p>'+table('Biến thể|mAP chính|mAP@200|Δ@200|Số đúng TB|Trống|Cứu|Hỏng|Trúng tên %',[[i,fmt(t['ap']),fmt(t['ap200']),ci(t['d200']),fmt(t['hits']),t['empty'],t['fixed'],t['broken'],fmt(t['name'])if 'name'in t else '–']for i,t in m.items()])+'</details></section>'
 return out
style='''body{background:#f6f6f0;color:#152932;font:16px/1.55 Segoe UI,Arial,sans-serif;max-width:980px;margin:auto;padding:20px}nav{display:flex;gap:20px;flex-wrap:wrap}a,strong,summary{color:#065d58}small{font-weight:400}h1,h2{line-height:1.2}h2{margin-top:40px}h3{margin-top:32px}h4{margin:0 0 10px}section{border-top:2px solid #126f68;margin-top:24px}summary{cursor:pointer;font-weight:700;padding:12px}article,.graph,.scroll{background:white;border:1px solid #dae1df;border-radius:12px;padding:16px;margin:16px 0;break-inside:avoid}.pics{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;text-align:center}figure{margin:0}img{max-width:100%;height:auto;border:1px solid #e5eae6}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}.scroll{overflow-x:auto}td,th{border-bottom:1px solid #dae1df;text-align:right;padding:6px}th:first-child,td:first-child{text-align:left}th{color:#526471}tr:hover{background:#f1f6f5}.row{display:grid;grid-template-columns:170px 1fr 200px;align-items:center;gap:8px;font-size:14px}.row span:last-child{text-align:right}.plot{height:32px;position:relative;background:linear-gradient(to right,transparent 49.8%,#9fabb2 49.8% 50.2%,transparent 50.2%)}.plot b,.plot i{position:absolute;top:14px;height:4px}.plot i{top:10px;width:12px;height:12px;border-radius:50%;margin-left:-6px}@media(max-width:660px){body{padding:10px;font-size:14px}.row{grid-template-columns:1fr auto}.plot{grid-column:1/3;grid-row:2}.pics{font-size:12px}.graph,article,.scroll{padding:9px}}'''
def flips():
 out='<p>Trong 96 lần chuyển trạng thái trống qua dot, có 20 lần một bên tìm được ít nhất 100 ảnh đúng, bên kia bằng 0. Với cosine có 5 lần như vậy, với Route thuần ảnh có 0. Hai ví dụ dưới đây gần trung vị số ảnh đúng ở mỗi chiều của 20 ca dot, chọn sau phân tích.</p>'
 aa,bb=[readj(R/str(k)/'flips.json')for k in range(2)]
 for (a,b),x,y in zip(readj(R/'flip.json'),aa,bb):
  assert x[0]==y[0] and a['words']==b['words']
  out+='<article><div class=pics>'+''.join(f'<figure><img width=224 height=224 src="data:image/png;base64,{im}" alt="{name}"><figcaption>{caption} · {name}</figcaption></figure>' for (name,im),caption in zip([x[0],x[1],y[1]],['Sketch','Ext-1 · top 1','Ext-2 · top 1']))+'</div><p>Top 5 từ &nbsp; '+esc(' / '.join(a['words']))+'</p>'+table('Đo trên cùng sketch|Ext-1|Ext-2',[['Ảnh đúng trong 200',a['count'],b['count']],['AP@200',fmt(a['ap']),fmt(b['ap'])]])+'</article>'
 return out
def evidence():
 out='<section><h2>Từ nào quyết định điểm của ảnh đứng đầu?</h2><p>Với phân bố từ q và p, dot là tổng qᵢpᵢ. Xét từ có tích lớn nhất. Nhóm tốt có top 1 đúng và ít nhất 100 ảnh đúng. Nhóm trống không có ảnh đúng trong top 200. Một từ chiếm phần lớn điểm ở cả hai nhóm.</p>'
 for k in range(2):
  p=R/str(k);d=readj(p/'dominance.json');r=readj(p/'explain.json');a,b=d['ok100'],d['blank'];u=d['paired'];e=r['example'][0]
  out+=f'<h3>Ext-{k+1} · {d["paired_n"]} ảnh nguồn có cả hai nhóm bản vẽ</h3><p>Mỗi ảnh nguồn có trọng số bằng nhau. Các cột là phần trăm, chênh lệch tính bằng điểm phần trăm. Khoảng 95% bootstrap theo lớp.</p>'
  out+=table('Đại lượng|Tốt|Trống|Trống trừ tốt',[[label,fmt(u[m][0]),fmt(u[m][1]),ci(u[m][2:])]for m,label in [('single','Tỷ trọng trung bình của từ lớn nhất'),('top1','Từ này đứng đầu ở sketch'),('outside','Từ này ngoài top 10 ở sketch')]])
  out+=f'<p>Trên toàn bộ {r["n"]} truy vấn trống, có {r["large_norm"]} ảnh đứng đầu có chuẩn lớn hơn ảnh đúng được dot xếp cao nhất. Chỉ {r["reversed"]} cặp đảo thứ tự khi chuyển sang cosine. So hai ảnh cố định khác với chấm lại toàn gallery.</p>'
  out+=f'<p>Ví dụ <strong>{e[0]}</strong>, ảnh đúng đầu tiên ở hạng {e[2]} theo dot. Từ <strong>{e[7][0]}</strong> chiếm {fmt(100*e[8][0])}% điểm ảnh {e[1]}. Cosine của ảnh sai là {e[5][0]:.4f}, của ảnh đúng là {e[5][1]:.4f}.</p>'
 return out+'<p>Phép phân tích này dùng nhãn sau khi đã có thứ hạng. Chọn nhóm theo kết quả chỉ mô tả liên hệ. Hai split có lớp chung và đều được dùng để phân tích.</p></section>'
def compile_html():
 z=readj(R/'shared.json');aa=z['all']['DRoute'];header=(R/'headline.txt').read_text('utf-8-sig') if (R/'headline.txt').exists()else ''
 doc='''<!DOCTYPE html><html lang=vi><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Điểm nghẽn truy hồi Sketchy · P236</title><style>'''+style+'''</style><body><nav><strong>P236 · CLIP ViT-B/32</strong><a href=#common>Giữ nguyên sketch</a><a href=#e1>Ext-1</a><a href=#e2>Ext-2</a></nav><h1>Sketch mất tín hiệu ở bước nào?</h1>'''+header+'''<p>Route thay truy vấn attention ở block cuối bằng truy vấn từ CLS ban đầu trên 49 patch. Nhánh qua từ so hai phân bố trên cùng 32.875 token. D là tích vô hướng, C là cosine. Prompt sketch gốc là <code>a drawing of a {}.</code>, gallery dùng <code>a photo of the {}.</code> Biểu đồ dùng 10.000 lượt bootstrap theo lớp với seed 42, khoảng 95% mô tả, chưa hiệu chỉnh đa kiểm định.</p><section id=common><h2>Đổi gallery, giữ nguyên truy vấn</h2><p>Cùng 2.231 sketch và cùng tập ảnh đúng ở từng lớp. Mười từ đầu khớp theo thứ tự ở cả 11 phép đọc. Chỉ thay tập ảnh âm, gồm cả số lượng và nội dung. Các truy vấn chuyển trạng thái trống được đếm từ Ext-1 sang Ext-2.</p>'''
 doc+=table('Dot · lớp|Số sketch|mAP@200 Ext-1|Ext-2|TB Δ tuyệt đối|Mới trống|Thoát trống'.replace('TB |ΔAP','TB Δ tuyệt đối'),[[i,t['n'],fmt(a['ext1']),fmt(a['ext2']),fmt(a['absD']),a['lost'],a['gain']] for i,t in z.items() for a in [t['DRoute']]])+flips()+'</section>'+evidence()+section(0)+section(1)+'</body></html>'
 (R/'P236.html').write_text(doc,'utf-8')
if __name__=='__main__':compile_html()

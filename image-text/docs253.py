from pathlib import Path
import csv
r=Path(__file__).parent
for i,title,role in [(253,'Ảnh hưởng của Route khi thay từ điển duy nhất','Route_Route'),(254,'Phân biệt cắt từ với chuẩn hóa lại photo','box'),(255,'Quyết định bằng xác suất trùng từ','collision'),(256,'Đảo vai chủ thể và bối cảnh','subject'),(257,'Bằng chứng chỉ thuộc về một từ','exclusive'),(258,'Kiểm tra tín hiệu từ patch theo độ sâu','d10'),(259,'Phân rã key và value','K10'),(260,'Attention giữa vùng rời','disjoint')]:
 p=r/f'P{i}';s=p/'scores.csv'
 if not s.exists():continue
 rows=list(csv.DictReader(s.open(encoding='utf8')));out=[f'# P{i} · {title}','',(p/'plan.md').read_text(encoding='utf8').strip().split('\n',1)[-1].strip(),'','| Split | Phép đọc | mAP | Chênh | CI 95% |','|---|---|---:|---:|---:|']
 for a in rows:
  mode=a.get('role',a.get('arm'));delta=a.get('delta',a.get('change_vs_P241'));out.append(f"| {a['split']} | {mode} | {float(a['mAP']):.3f} | {float(delta):+.3f} | [{float(a['lo']):+.3f}, {float(a['hi']):+.3f}] |")
 out+=['','Ext-1 dùng AP toàn gallery. Ext-2 dùng AP@200. Tất cả photo giữ trùng. Bootstrap 10.000 lần ghép theo lớp. Không phải đánh giá độc lập.']
 if i==253:out+=['Chênh so với cùng cách đọc ở P241. Xem factorial.csv để tách tương tác và hindsight.csv cho cận hậu nghiệm có dùng nhãn.']
 if i==254:out+=['box so với all, both và query so với box. Cột query là đối chứng bất biến thứ hạng khi nhân hằng dương cho toàn bộ điểm của một sketch. Chi tiết theo độ phủ trong nested_effect.csv.']
 if i>=255:
  z=[a for a in rows if a['role']==role];out.append('So với Route trên đúng 40 truy vấn mỗi lớp. '+('Loại theo ngưỡng hiệu ứng hoặc CI.' if any(float(a['delta'])<1.5 or float(a['lo'])<=0 for a in z)else 'Chờ kiểm tra đủ đối chứng.'))
 if len(set(a['split']for a in rows))==1:out+=['Mới có một split được kiểm tra.']
 (p/'README.md').write_text('\n'.join(out)+'\n',encoding='utf8')

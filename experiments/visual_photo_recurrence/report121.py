from fetch import D,rd,sha
import csv,json
m=rd(D/'overlap.json');s=rd(D/'scale_posthoc.json');a=list(csv.DictReader((D.parent/'P120/metrics.csv').open()))[:5]
def f(x):return f"{x['mean']:.3f} [{x['ci'][0]:.3f}, {x['ci'][1]:.3f}]"
t=['# P121 · Ảnh sai lặp giữa các lớp sketch','','CLIP gốc ưu tiên cùng một số photo sai trên nhiều lớp truy vấn. Khi thay bằng FP, chỉ số lặp tuyệt đối giảm 5,622 [4,575, 6,602]. Chưa xác định phép tính gây lỗi. P122 kiểm tra từng thành phần ở block 12.','','|Cách đọc|@all|@200|Thật trừ nền [CI95]|% tổn thất|Chuẩn hóa [CI95]|','|---|---:|---:|---:|---:|---:|']
for v in a:
 k=v['mode'];x=m[k+'_'+k];t.append(f"|{k}|{float(v['mAP']):.3f}|{float(v['mAP200']):.3f}|{f(x['diff'])}|{x['share_pct']['mean']:.3f}|{f(s[k]['norm'])}|")
t+=['','Đối chiếu hai lớp sketch khác nhau. Một bên cho phân bố tổn thất 1/(Rr) theo ID ảnh sai, bên kia cho xác suất từng ảnh sai lọt top 200. Nhân vô hướng rồi trừ kỳ vọng tráo ID trong từng lớp photo, nhân 100. Giữ lần lượt từng bên của CLIP, mức giảm vẫn dương, 5,387 và 5,454. Các số này không cộng thành gain mAP.','','Phân tích bổ sung chia mỗi phân bố cho tổng riêng rồi nhân tích vô hướng đã trừ nền với 17.100. Giá trị 12,984 là độ lặp dư theo đơn vị 1/17.100. Chỉ dùng sau chấm. Đây là chẩn đoán trên 25 lớp Ext‑1 đã khảo sát. Giữ nguyên ảnh trùng. Khác lớp vẫn có thể gần nghĩa. Bootstrap ghép theo lớp 10.000 lần, seed 42.','','[Khóa và tiền lệ](plan.md) · [Đối chứng chéo](overlap.json) · [Chuẩn hóa](scale_posthoc.json) · [Worker gốc](../P120/validation.json). Chạy nhánh `research/visual-photo-recurrence` bằng `overlap.py` và `scale.py` sau khi có hai tệp obs. Thời gian hai phần 343 và 340 giây, sai số AP dưới 2 × 10⁻⁷.']
(D/'README.md').write_text('\n'.join(t)+'\n',encoding='utf8');print('\n'.join(t[:11]))

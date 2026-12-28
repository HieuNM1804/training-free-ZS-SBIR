from audit import *
rows=[['split','group','n','apwin_geP','baseP','winnerP','p_le5','rank_median','exact','best_rank_ap','p_win','high_ap_low_prec']];lines=['# P279. Khi một từ xếp thấp có thể sửa thứ hạng','', 'Chẩn đoán có nhãn sau chấm trên 40 truy vấn mỗi lớp, giữ nguyên mọi photo. Chọn từ cho AP cao nhất trong 32 từ của sketch dùng toàn bộ gallery. Đây là con số lạc quan do chọn sau khi biết đáp án. Kiểm tra chuyển nửa gallery riêng ở P274 và P277.','']
for k in (0,1):
 p=A/'support279a'/str(k);m,y,x=read(p);b=x[:,1,0];w=x[:,5:,0].argmax(1);j=np.arange(len(w));a=x[j,w+5,0];pr=x[j,w+5,1];ref=x[:,1,1];g=a>b+20
 matched=sum(int(t['same_name'])for t in csv.DictReader((A/'winner.csv').open())if int(t['split'])==k+1)
 for label,v in [('all',b>=0),('recover',g)]:
  rows.append([k+1,label,v.sum(),np.sum((pr[v]>=ref[v])&(a[v]>b[v])),ref[v].mean(),pr[v].mean(),(pr[v]<=5).sum(),np.median(w[v]+1),matched if label=='recover' else '',a[v].mean(),(pr[v]>ref[v]).sum(),((a[v]>80)&(pr[v]<=5)).sum()])
 lines+=['## Ext-'+str(k+1),'',f'Trong {g.sum()}/{len(g)} truy vấn có thể tăng trên 20 AP, từ chọn sau chấm trùng chính xác tên lớp ở {matched} trường hợp. Hạng trung vị là {np.median(w[g]+1):g}. Precision tăng ở {(pr[g]>ref[g]).sum()}/{g.sum()} và trung bình từ {ref[g].mean():.2f} lên {pr[g].mean():.2f}. Vẫn còn {(pr[g]<=5).sum()} trường hợp precision không quá 5%.','']
table(A/'precision_checks.csv',rows);lines+=['So sánh chuỗi chính xác không bao hàm đồng nghĩa. Không lấy từ trong bảng làm tài nguyên suy luận. Xem [từng lớp](winner.csv), [độ sâu](depth_ceiling.csv) và [precision](precision_checks.csv).'];(A/'README.md').write_text('\n'.join(lines),encoding='utf8');print(rows)

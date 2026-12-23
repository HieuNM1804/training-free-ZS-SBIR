# Phần đóng góp của điểm chung giữa các tên trong cùng một photo

23/12/2026 · `research/last-affine-factors` trên `4922e206` · Ext‑1 phát triển · [Kế hoạch](role_meangate-plan.md) · [Kết quả](role_meangate.txt) · [Kiểm tra](../../../experiments/ext1_pair_replay/role_meangate_report.py) · [Đối chứng B1 và W₀](role_crossbeta.md)

Giữ phân bố sketch p và 601 vector text phía photo của W₀. Gọi L là vector cosine giữa một photo và 601 tên. So sánh tích vô hướng của p lần lượt với L, L trừ trung bình theo 601 tên của riêng ảnh và softmax(100L). β dưới đây là độ dịch LayerNorm cuối của photo. Hai cột tuyến tính chỉ dùng để chẩn đoán. B1 gốc dùng cơ sở text khác.

| Sketch | β photo | Tuyến tính | Trừ trung bình | Softmax |
|---|---|---:|---:|---:|
| B1 | bỏ |26,944|64,046|64,058|
| B1 | gốc |31,753|64,428|71,810|
| W₀ | bỏ |47,410|66,407|67,530|
| W₀ | gốc |52,200|66,620|74,587|

Với β gốc, hiệu mức tăng bước đầu trừ mức tăng bước sau là +25,292 [19,417 đến 31,755] cho sketch B1 và +6,452 [2,506 đến 11,200] cho W₀. Cả hai qua tiêu chí đã đặt. Lợi ích softmax so với trừ trung bình khi khôi phục β tăng thêm +7,371 [5,145 đến 9,617] và +6,846 [4,544 đến 9,531]. Đây là kết quả có điều kiện trên cùng cơ sở text W₀. Không cộng các chênh lệch này vào kết quả B1.

Với sketch W₀ và β gốc, từ trừ trung bình sang softmax tăng +7,968 [5,132 đến 10,739] mAP theo lớp. AUC ảnh nguồn trong lớp đổi từ 60,802 sang 58,988, hiệu −1,814 [−3,643 đến +0,053]. Chưa đủ bằng chứng kết luận AUC giảm. Bootstrap ghép cặp theo 25 lớp, 5.000 lượt seed 42, gallery cố định giữ toàn bộ ảnh trùng. Chưa kiểm chứng sang từ điển khác.

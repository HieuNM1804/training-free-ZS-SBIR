# Bao nhiêu biến thiên còn lại khi ghép ngẫu nhiên bản vẽ trong lớp?

18/12/2026 · [Đăng ký sau phân rã](role_groupnull-plan.md) · [CPU](../../../experiments/ext1_pair_replay/role_groupnull_report.py) · [Bảng](role_groupnull.txt) · [Phân rã gốc](role_anova.md)

Với N truy vấn từ S nguồn, phép chiếu trừ đi trung bình mỗi nguồn có hạng N−S và triệt tiêu vector hằng. Trung bình qua mọi hoán vị, ma trận phép chiếu có cùng phần tử đường chéo và cùng phần tử ngoài đường chéo nên là bội của phép trừ trung bình lớp. Dấu vết xác định hệ số (N−S)/(N−1). Đã kiểm tra trên 5.880 hoán vị nhỏ. Đây là kỳ vọng của thành phần chi phí trong nguồn. Đổi cách chia nhóm sau khi chấm không đổi tổng mAP.

| Biểu diễn | Nhóm ngẫu nhiên | Đúng nguồn | Giảm tương đối |
|---|---:|---:|---:|
| B1 |20,07|17,90|10,78%|
| R |18,06|16,22|10,21%|
| z |14,90|13,46|9,64%|

Cùng nguồn làm giảm biến thiên ở cả 25 lớp với từng phương pháp. Chênh tương đối R trừ z là +0,57 [−0,38, 1,55] điểm phần trăm. Chưa đủ bằng chứng để xếp thứ tự hai phương pháp theo số này. Không quy biến thiên trong nguồn cho riêng phong cách vẽ.

Trong phần thay đổi theo bản vẽ, lợi thế z so R sau khi lấy trung bình trên ảnh đúng là −0,056 [−0,875, 0,856] điểm. Phần phụ thuộc ảnh đúng là +2,813 [1,755, 4,003], trong đó +2,703 [1,669, 3,877] phụ thuộc cả ảnh sai. Đây là chẩn đoán sau quan sát, chưa phải bằng chứng nhân quả. CI bootstrap ghép 25 lớp, 5.000 lần seed 42.

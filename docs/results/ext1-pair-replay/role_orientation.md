# Tương tác theo vị trí đóng góp nhiều hơn trung bình toàn ảnh

18/12/2026 · research/patch-head-dependence · e04f01ef · T4 · Ext‑1 phát triển · [Thiết kế](role_orientation-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_orientation.py) · [CPU](../../../experiments/ext1_pair_replay/role_orientation_report.py) · [Kết quả](role_orientation.txt) · [Dữ liệu](role_orientation.npz)

Tách [tích chéo X](role_mixed.md) giữa nội dung trung bình và chi tiết patch thành G từ hai vector trung bình sau attention và L từ đồng biến tại từng vị trí. Giữ nguyên hai tự tích A+B, chuẩn hóa, CLIP, RGB và các ảnh trùng. F thay hướng trung bình trong G bằng CLS cô lập và giữ cùng chuẩn L1 của G.

| Thành phần | mAP | P@100 | Thắng nguồn (%) |
|---|---:|---:|---:|
| A+B |68,822|75,567|61,786|
| A+B+G |71,149|77,232|62,140|
| A+B+L |71,804|77,593|62,287|
| A+B+L+F |71,556|77,478|62,300|
| R đầy đủ |72,526|78,078|62,376|

Bình quân qua hai thứ tự, G đóng góp +1,524 và L +2,180 mAP. G trừ L là −0,655 [−1,210, −0,123]. Tương tác −1,605 [−2,086, −1,190] và âm ở cả 25 lớp. Không thể cộng mức tăng khi thêm từng phần riêng rẽ. Thay G bằng F làm giảm 0,969 mAP [0,595, 1,386] nhưng chưa làm giảm rõ tỷ lệ thắng nguồn. Giả thuyết cần hướng riêng trên cả hai tiêu chí không đạt. Không có cấu hình nào vượt R và CR. CI95 bootstrap ghép 25 lớp 5.000 lần seed 42. L đo đồng biến cùng vị trí. Thứ tự tuyệt đối hay hình dạng chưa được kiểm tra bằng phép tách này.

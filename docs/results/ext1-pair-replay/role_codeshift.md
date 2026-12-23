# Cùng tên dự đoán có chỉ cùng lớp khi chuyển miền?

23/12/2026 · Ext‑1 phát triển · [Cận](role_codecap.md) · [Thiết kế](role_codeshift-plan.md) · [Phân tách](role_codecause-plan.md) · [Số liệu](role_codeshift.txt) · [Điểm từng cách đọc](role_codecause.txt) · [Mã phân tích](../../../experiments/ext1_pair_replay/role_codeshift_report.py) · [Mã đối chứng](../../../experiments/ext1_pair_replay/role_codecause_report.py)

Chia 100 nguồn mỗi lớp thành hai nhóm 50. Đối với mỗi sketch, đo tần suất lớp đúng trong các sketch và photo có cùng tên đứng đầu ở nhóm nguồn còn lại. Giữ mỗi nguồn cùng khối lượng. Nhóm dưới đây chỉ gồm sketch có tên xuất hiện ở cả hai miền và tần suất lớp đúng cao hơn trong sketch. Tất cả điểm dùng đủ 17.100 photo. Không sử dụng nhãn hay sketch khác trong truy hồi.

| Hệ | Chung hai miền | Nhóm đang xét | Chỉ tên đầu | Bỏ tên đầu | Đầy đủ |
|---|---:|---:|---:|---:|---:|
| B1 |10.179|3.104|49,43|58,82|63,15|
| Z |6.529|337|19,45|54,70|51,06|

Z tăng 31,61 khi chuyển từ chỉ tên đầu sang đầy đủ, nhưng thua bỏ tên đầu 3,64 [2,49 đến 4,64]. Nếu biết trước đúng nhóm này và luôn bỏ tên đầu tại đó, toàn tập chỉ tăng 0,0865 điểm. B1 có hiệu ứng ngược chiều với CI chứa 0. Không đề xuất dùng bộ lọc nhóm. Kết quả mô tả trên mẫu, bootstrap 25 cụm lớp 5.000 lần giữ cố định nhóm và cách chia. Đã thử thêm lấy một sketch mỗi nguồn 32 lượt. Chưa thể xem chênh lệch giữa hai miền là nguyên nhân.

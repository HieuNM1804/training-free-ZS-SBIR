# Phiếu đúng còn sót lại trên 2.550 truy vấn thua ở cả hai block

[Kế hoạch](redraw_votes-plan.md) · [Mã phân tích](../../../experiments/ext1_pair_replay/redraw_votes_report.py) · [Kết quả](redraw_votes.txt) · [Phiếu](ink_vote.npz) · [Nhóm](redraw_peak.md)

Ext‑1 phát triển, CPU đọc lại kết quả T4, `research/redraw-routing-factorial`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Lưu ý có hai phép đọc khác nhau. Chọn nhóm bằng trung bình các value đã chuẩn hóa của ô có nét, còn phiếu của mỗi ô tính trên đóng góp sau nhân attention theo head nhưng trước tổng các ô. Mỗi phiếu so với 25 lớp theo trung bình cosine, loại ảnh nguồn trong chẩn đoán. Toàn bộ gallery vẫn được giữ trong AP.

| Số phiếu đúng | Số sketch | Mất AP quy ra toàn tập |
|---|---:|---:|
| 0 |726|4,741|
| 1 |479|2,887|
| Từ 2 đến nửa số ô có nét |1.337|6,671|
| Từ 2 và quá nửa |8|0,027|

Từ 2 phiếu trở lên có 6,699 [5,110, 8,385] điểm mất trên 14.179 truy vấn. Chưa biết đây có phải các ô hữu ích khi xếp hạng ảnh thực hay chỉ là trùng lớp ngẫu nhiên. Chưa đủ điều kiện làm MVP.

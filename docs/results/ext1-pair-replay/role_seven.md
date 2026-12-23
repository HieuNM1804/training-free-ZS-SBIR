# Lỗi chung có còn khi so ảnh trực tiếp?

Ext‑1 phát triển, 14.179 sketch và 17.100 photo kể cả trùng. [Thiết kế](role_seven-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_bseven.py) · [Bảng](role_seven.txt) · [Kiểm tra](../../../experiments/ext1_pair_replay/role_seven_report.py). Phiên Kaggle hai T4 tái tạo nguyên tệp native_support.npz và khớp từng AP, P@100 của bảy cách đọc. Chỉ dùng bản pure visual zero-data 69,159. Bootstrap ghép 25 lớp, 5.000 lần, seed 42.

Mỗi cặp đảo sai tính theo hạng ảnh đúng trong B1 hoặc Z. Gọi T là tổng chi phí trong ô, S là phần sai ở cả sáu đầu đọc qua tên, V là phần cũng sai ở pure visual, J là giao của S và V. Đối chứng giữ tỷ lệ biên ngay trong ô, với kỳ vọng SV/T cho ô khác rỗng. Bảng ghi tỷ lệ quan sát và mức vượt đối chứng trên tổng S.

| Cố định | B1 | Z |
|---|---:|---:|
| Tỷ lệ pure visual sai trong S |73,09%|72,45%|
| Chênh khi giữ truy vấn |16,55|14,18|
| Thêm lớp của ảnh sai |7,86|8,83|
| Thêm ảnh đúng, thả lớp ảnh sai |14,13|11,01|
| Thêm cả hai [CI95] |4,29 [3,64, 5,17]|4,73 [4,19, 5,29]|

Giao chiếm 4,125 và 5,024 điểm trên tổng phần mất AP. Sau cố định cả ba, phần vượt kỳ vọng còn 0,242 [0,188, 0,303] và 0,328 [0,247, 0,429] điểm, dương trên 25/25 lớp ở mỗi hệ. Đây là đồng thuận xếp sai, chưa phải mức có thể cải thiện. Các ô một đối thủ đóng góp chênh bằng 0 theo cấu trúc. Nhiều ảnh cùng lớp có thể khác độ khó. Tất cả đầu đọc dùng chung backbone. Không có thông tin từ nhãn nào đi vào thuật toán truy hồi.

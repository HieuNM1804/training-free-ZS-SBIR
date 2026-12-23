# Lỗi chung qua sáu cách đọc có lớn hơn kỳ vọng?

Ext‑1 phát triển. [Thiết kế](role_persistnull-plan.md) · [Đầu vào](role_sixread.md) · [Mã](../../../experiments/ext1_pair_replay/role_persistnull_report.py) · [Kết quả](role_persistnull.txt).

Giữ cố định từng sketch và các cặp sai ở cả ba đầu đọc sau MLP. Cân theo chi phí AP trong bảng xếp hạng được xét. Kiểm tra sự kiện cả ba đều sai trước MLP. Đối chứng thứ nhất giữ tỷ lệ sai của từng đầu đọc. Đối chứng thứ hai giữ cả ba bảng liên hợp hai chiều và chọn phân bố có entropy lớn nhất. Trong bảng 2 × 2 × 2, bậc tự do còn lại cộng một lượng ở ô có số bit 1 lẻ và trừ cùng lượng ở ô chẵn. Nghiệm nội tại cân bằng tích 4 ô chẵn và 4 ô lẻ. Xét cả trường hợp biên khi chỉ có đúng một nghiệm khả thi.

| Cân theo | Độc lập | Giữ liên hệ từng đôi | Đo được | Phần dư so từng đôi, điểm phần trăm [95%] |
|---|---:|---:|---:|---:|
| B1 |73,16%|76,22%|76,29%|0,065 [0,053, 0,081]|
| Z |73,02%|75,76%|75,81%|0,052 [0,041, 0,068]|

Quy phần dư về AP được khoảng 0,0048 điểm ở cả hai hệ. Cả hai đối chứng đều dùng chính dữ liệu đo để giữ các phân phối biên. Đây là mô tả phần tương tác ba chiều, không dự báo ngoài mẫu. Không thể từ đó quy lỗi cho một tầng hoặc công bố mức tăng truy hồi. CI95 bootstrap 25 lớp ghép, 5.000 lượt, seed 42. [Bước đo độc lập với nhánh từ](role_seven-plan.md).

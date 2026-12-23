# Đổi cách đọc 601 tên ảnh hưởng thế nào tới truy hồi?

23/12/2026 · Ext‑1 phát triển · CLIP ViT‑B/32 · 14.179 sketch, 17.100 photo giữ trùng. [Kế hoạch](role_poolfactor-plan.md) và [bảng theo đầu đọc](role_poolstage.txt). Nhãn và cặp nguồn chỉ dùng để chấm. Khoảng 95% từ 5.000 lượt bootstrap ghép theo 25 lớp, seed 42, gallery cố định.

| Đầu đọc | Từ điển riêng | mAP theo lớp | Ảnh nguồn thắng một nguồn khác cùng lớp |
|---|---|---:|---:|
| B1 | 601 tên | 68,803 | 58,101% |
| W₀ | 601 tên | 74,587 | 54,454% |
| Z | 32.875 từ đơn | 75,101 | 55,324% |

B1 dùng k=601 và β=30. Sketch tạo một vector tổng hợp từ các biểu diễn chữ phía photo đã biến đổi rồi so cosine với photo. W₀ và Z dùng softmax trên 100 lần cosine với câu mô tả tương ứng từng miền rồi lấy tích vô hướng hai phân bố. Thay bộ tên W₀ bằng bộ từ đơn cho +0,514 [−4,266, 6,291], 7/25 lớp tăng. Không ghép hai bộ, không tách được ảnh hưởng của kích thước khỏi thành phần từ.

[Đổi từng phía](role_poolcross.txt) cho 68,951 khi chỉ thay sketch, 71,810 khi chỉ thay photo và 74,587 khi thay cả hai. Tương tác +2,629 [0,286, 5,672]. Tổng tăng 5,785 [2,583, 8,945]. Tỷ lệ thắng được lấy trung bình khi so nguồn thật với từng ảnh trong 99 nguồn còn lại của lớp, hòa tính nửa điểm. Tỷ lệ giảm 3,647 điểm % [−4,700, −2,657]. Đây là phép chẩn đoán riêng, không thay chỉ số chính.

[Phân rã bốn yếu tố](role_poolfactor.txt) tách thứ tự tên và dãy giá trị đã sắp xếp trên mỗi phía. Kiểm tra đủ 16 trạng thái, AP khớp từng truy vấn với [bảng cũ](role_b1spectrum.txt). Lấy trung bình 24 thứ tự chuyển đổi. Dãy giá trị photo đóng góp +3,821 [1,255, 6,440] mAP và −2,953 [−3,894, −2,087] điểm % thắng nguồn khác. Thứ tự tên photo đóng góp +0,407 và +0,051 tương ứng. Chênh lệch giữa hai đóng góp là +3,415 [0,888, 6,026] và −3,004 [−3,949, −2,100]. Dãy giá trị bao gồm cả khác biệt về phép chiếu và chuẩn hóa. Chưa thể quy toàn bộ cho softmax hay cho việc CLIP mất thông tin về hình dạng.

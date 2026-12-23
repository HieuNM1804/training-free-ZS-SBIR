# MLP 11 làm giảm khả năng gọi tên ngay tại chỗ. Nó có hại cho truy hồi cuối không?

22/12/2026 · `research/b1-penultimate-write` · Nền `4922e206` · Chỉ Sketchy Ext‑1 phát triển. [Dấu vết 25 vị trí](role_b1trace.txt) cho thấy H của sketch B1 giảm 24,91 → 14,83 qua MLP 11 rồi tăng lên 57,51 ngay sau attention 12. W₀ giảm 22,79 → 10,63 rồi tăng lên 58,29. Tín hiệu được ghi ở block 11 có thể cần cho attention 12, trong khi phần chạy thẳng vào luồng residual không cần thiết hoặc còn gây hại.

Ở mỗi sketch, u là CLS sau attention 11, m là thay đổi của CLS qua MLP 11. Z là 49 patch sau block 11, giữ nguyên. A(c,Z) là đầu ra attention 12 dành cho CLS, gồm key và value CLS, sử dụng ln_1 như gốc. Đặt

$$h_{ij}=u+i m+A(u+j m,Z),\quad i,j\in\{0,1\}.$$

Mỗi h đi qua toàn bộ MLP 12, residual, ln_post và phép chiếu gốc. i điều khiển đường trực tiếp, j điều khiển đầu vào attention, gồm cả tự attention. Thay đổi ở đường thứ hai không thể quy riêng cho query. So với [đường CLS → patch → CLS](role_contrast.md), ở đây giữ patch đúng nguyên bản và chỉ kiểm tra lần ghi vào CLS tiếp đó. Dùng B1 và W₀ gốc độc lập. Cùng gallery chuẩn và cùng 601 từ, không trộn điểm. Thực hiện bốn phép can thiệp trên cùng một lượt ảnh chuẩn. Không thay đổi RGB, không huấn luyện, không dùng ảnh khác để mã hóa. Các trạng thái chéo là đối chứng nhân quả trong mạng.

Trung bình đóng góp của i qua j và j qua i. Điều kiện ủng hộ giải thích ghi xấu nhưng dẫn hướng tốt là tác dụng trực tiếp lên AP âm và tác dụng qua attention dương ở cả hai độ sâu, CI95 không chứa 0 với cả B1 và W₀. Tính tương tác, chênh H và số truy vấn trượt toàn bộ top 200. Tách AP theo sketch có H giảm qua MLP 11, tăng hoặc không đổi, chỉ sau chấm. Đo hiệu chọn bằng nhãn giữa 11 và 01, hiệu chọn giữa cả bốn trạng thái. Khi cận sau không đủ 1,5 điểm so với 11 thì dừng cả hướng chọn đường theo từng ảnh. Không dùng nhãn để truy hồi. Với W₀ cần hơn 76,168 mAP, CI dương so B1 × W₀, chênh ≥4 với B1 gốc mới cân nhắc như MVP. Không chọn cấu hình theo số đo. Bootstrap 5.000 lần ghép 25 lớp, seed 42. Giữ 14.179 sketch và 17.100 photo gồm mọi bản trùng.

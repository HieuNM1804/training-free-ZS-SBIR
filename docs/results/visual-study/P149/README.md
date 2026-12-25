# P149 · Mất thứ hạng của ảnh nguồn ở attention 11

**Bác H1 và H2.** Khi dùng cùng đầu đọc FP, MLP 11 tăng cả hai biên trung bình. Xác suất ảnh nguồn thắng một dương khác cùng lớp giảm ngay ở bước attention 11 và chưa thấy phục hồi ở MLP. Chưa thể gán tác động cho phía sketch hay photo. Kiểm tra tiếp bằng hai ô chéo với cùng bộ ba trong P147.

Biên I so ảnh nguồn với các dương khác, C so các dương khác với âm, G so nguồn với âm. Đơn vị cosine. AUC là xác suất nguồn thắng trong lớp, hòa tính nửa. AUC và AP dùng thang 100. Mỗi hàng là hiệu ghép với CI95 cụm lớp.

|Đổi đầu đọc|ΔI|ΔC|ΔG|ΔAUC|ΔAP ngoài nguồn|ΔAP|
|---|---|---|---|---|---|---|
|Att11|-0.01030 [-0.01312, -0.00760]|-0.06252 [-0.07267, -0.05151]|-0.07283 [-0.08326, -0.06141]|-2.11343 [-2.73207, -1.51284]|-4.95838 [-7.17778, -3.13421]|-4.96612 [-7.18943, -3.13966]|
|MLP11|0.00813 [0.00392, 0.01264]|0.10281 [0.08305, 0.12377]|0.11094 [0.09121, 0.13156]|-0.05713 [-1.09520, 1.06332]|7.25175 [4.53470, 10.00074]|7.26030 [4.53928, 10.01306]|
|Block11|-0.00218 [-0.00591, 0.00184]|0.04029 [0.02489, 0.05649]|0.03812 [0.02241, 0.05447]|-2.17057 [-3.32563, -0.90092]|2.29337 [-0.05016, 4.67861]|2.29418 [-0.05222, 4.68310]|
|FP_CLIP|0.03130 [0.02151, 0.04257]|0.24248 [0.21325, 0.27201]|0.27379 [0.24575, 0.30171]|5.67927 [3.31484, 8.22656]|38.93657 [34.36071, 43.78028]|38.99827 [34.41329, 43.85305]|

Trong 90,68% truy vấn tăng C từ A11 tới FP, chỉ 41,61% giảm I [38,07, 45,04]. Cho 2.500 nguồn trọng số bằng nhau cũng bác hai dự đoán. Tỷ lệ điều kiện sau attention có mẫu ở 21 lớp, giữ đầy đủ 25 lớp trong lấy mẫu lại. Lần chạy đầu dừng khi đòi từng lớp có mẫu. Sau khi sửa kiểm tra mẫu số tổng, cả 10.000 lượt đều hợp lệ. Không đổi tập hay ngưỡng. Không có phương pháp mới ở đây.

[Đăng ký trước](plan.md) · [Kết quả](decision.json). Chạy check.py tại workspace với các phân đoạn riêng P144 trên Ext‑1. Kiểm tra SHA của 142 phần. Không đưa nhãn hay liên kết nguồn vào encoder. Các phép dò B10, A11, FP cùng đọc 49 patch. Tham chiếu CLIP gốc là hàng đầu ra ảnh gốc của P144.

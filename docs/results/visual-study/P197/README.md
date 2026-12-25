# P197 · Hai chỉ dấu độ dễ của bản vẽ không dự báo được lợi thế key phía sketch

Trên 14.179 truy vấn Ext‑1 đã chấm, ngay cả khi biết đáp án và chọn từng truy vấn giữa Psham, K và KV, mAP chỉ đạt 72,115. Mức tăng 1,762 [1,369, 2,210] so Psham dưới ngưỡng 2 trên mẫu đã đo. Khoảng bất định chứa 2. Đây là cận của cách chọn giữa ba bảng xếp hạng, không dùng để suy luận.

Với 2.499 ảnh nguồn có ít nhất hai sketch, chênh AP giữa key và value đổi dấu ở 26,06% và 30,06% cặp bản vẽ ứng với hai góc. Trọng số đều trong nguồn, giữa nguồn trong lớp và giữa lớp. Tương quan nội nguồn sau trừ tích chéo nguồn chỉ 0,059 [0,027, 0,093] và 0,060 [0,034, 0,087]. Hiệu photo trừ sketch 0,019 [−0,017, 0,053]. H1 đạt, H2 trượt.

Đo thăm dò trên hai nhóm 625 và 500 nguồn tách biệt. Sau kiểm soát độ tập trung hoặc độ lớn, chỉ dấu P154 và P157 tương quan với chênh AP Psham trong cặp lần lượt 0,301 và 0,215. Với chênh lợi thế key ở phía sketch chỉ −0,004 [−0,105, 0,099] và −0,010 [−0,104, 0,087]. H3 và H4 trượt, H5 đạt. Không dùng hai chỉ dấu để chọn đường đọc. CI95 ghép 25 lớp, 10.000 lượt seed 42. Phân tích sau chấm, không tuyển phương pháp.

[Đăng ký](plan.md) và [số liệu](decision.json). Chạy audit.py với kho điểm P194, chỉ dấu P154 và P157. Chạy check.py với agg.npz để tái lập kiểm định.

# P140 · Các khoảng điểm giao nhau

Ghép theo tích giữa hai nhóm lỗi có khoảng điểm giao nhau. Kết quả tăng có thể do cận chưa đủ chặt. P141 kiểm tra bằng phép ghép tối ưu trên cùng mẫu.

|Cặp so sánh|Đều, điểm [CI95]|Theo hạng, điểm [CI95]|
|---|---:|---:|
|CLIP|0.1662 [0.1037, 0.2326]|0.5902 [0.3443, 0.8518]|
|NP|0.2212 [0.1389, 0.3046]|0.9777 [0.5304, 1.5208]|
|Qfix|0.2457 [0.1541, 0.3402]|1.0677 [0.5958, 1.6250]|
|Pfix|0.2226 [0.1381, 0.3110]|1.0036 [0.5441, 1.5436]|
|FP|0.2470 [0.1523, 0.3458]|1.0761 [0.6002, 1.6257]|
|FP − CLIP|0.0808 [0.0305, 0.1349]|0.4859 [0.1857, 0.8730]|
|FP − NP|0.0258 [0.0019, 0.0534]|0.0983 [0.0249, 0.1763]|
|Qfix − Pfix|0.0231 [0.0071, 0.0365]|0.0641 [0.0048, 0.1223]|

Đơn vị là 100 lần khối lượng so sánh theo [kế hoạch](plan.md). Mẫu số trọng số đều bao gồm cả các cặp đúng. Chỉ họ ràng buộc được xét thay đổi. Không dùng làm ước lượng độ tăng mAP hay cận trên cho encoder ảnh. Cận chỉ áp dụng khi mỗi photo có một hàm biến đổi điểm tăng cố định cho mọi sketch.

Sketchy Ext‑1, 14.179 sketch, 153.600 cặp photo lấy có hoàn lại từ 300 cặp lớp. CI95 bootstrap hai đầu lớp 10.000 lượt seed 42 có điều kiện trên mẫu. Tính trên Kaggle sau chấm P128, tách khỏi đường truy hồi. Lưu mã pairs.py, khóa đầu vào trong lock.json và các tổng theo cặp lớp trong agg.npz. Chạy check.py từ workspace để kiểm tra lại, giữ tệp lượt trước liền kề để đối chiếu khi cần.

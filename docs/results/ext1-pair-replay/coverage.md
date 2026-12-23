# Bao nhiêu AP có thể phục hồi nếu chỉ sửa lỗi gần sát?

[Giả thuyết](coverage-plan.md) · [Mã đo](../../../experiments/ext1_pair_replay/coverage.py) · [Tái lập](../../../experiments/ext1_pair_replay/coverage_report.py) · [Theo truy vấn](coverage.npz) · [Bootstrap](coverage.txt)

Ext‑1 phát triển. 14.179 truy vấn, 17.100 ảnh, 25 lớp, 5.000 lần lấy mẫu lại theo lớp, seed 42. `research/sketch-principal-transport`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, T4. Dùng thứ tự topk CPU sau biến đổi float32 của evaluator. AP tái tạo sai lệch tối đa dưới 1,87 × 10⁻⁷ so với AP gốc trên cả hai biểu diễn. Kiểm tra từng dòng bằng hai cách tính độc lập ở cả hai dung sai.

| Biểu diễn | Dung sai | Chi phí trên các ảnh đúng ghép được | Chi phí của chính cặp đảo gần | Tăng mAP tối đa [95%] |
|---|---:|---:|---:|---:|
| Fixed-prefix zero-data |0,001|94,52%|1,68%|0,183 [0,152, 0,216]|
| Fixed-prefix zero-data |0,0001|63,04%|0,17%|0,018 [0,015, 0,022]|
| Moment sketch |0,001|95,73%|5,75%|0,394 [0,315, 0,488]|
| Moment sketch |0,0001|74,55%|0,60%|0,039 [0,031, 0,048]|

Một ảnh đúng bị đẩy xa có thể nằm sát một ảnh sai, song có hàng trăm ảnh sai khác đứng cao hơn nhiều. Ghép sát phát hiện sự khác biệt trong biểu diễn trên các ảnh đang mất AP. Dùng chính các cặp này để ước lượng mức tăng AP dễ tạo kỳ vọng sai. Hai thang điểm khác nhau nên không so trực tiếp độ lớn của cùng dung sai giữa hai biểu diễn.

Cận trên chỉ áp dụng khi giữ nguyên trật tự mọi cặp khác nhãn cách xa hơn dung sai. Mức tăng tính bằng nhãn đúng chỉ dành cho chẩn đoán. Mốc 71,183 vẫn cách 71,39 đúng 0,207 điểm, nhỏ hơn 0,394. Kết quả không loại trừ về mặt toán học khả năng vượt mốc từ moment. Không dùng nhãn, dịch điểm hay đổi thứ tự trong mô hình.

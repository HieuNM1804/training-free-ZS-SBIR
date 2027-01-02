# Tách khuynh hướng chọn phía khỏi khả năng chọn đúng

[Trên 49 trục](PATCH_AXIS_RESULTS.md), luôn chọn phản chiếu có thể thắng dự đoán G hoặc Q. So G, Q và đảo dấu Q với luôn phản chiếu và thay bằng dự đoán từ sketch khác lớp có cùng hạng gần FP. Đối chứng chọn ngẫu nhiên giữ tỷ lệ hai dấu của từng sketch.

Đo độ đúng cân bằng riêng trong từng sketch có cả hai loại thắng, chênh AP với tráo dấu, và chênh với kỳ vọng lớp khác. Tách 49 và 12 patch gần FP theo [kiểm tra trước](ROUTING_CUTOFF_RESULTS.md). Cần hơn 50% và cả hai đối chứng với CI dương trước khi phát triển. Chỉ hậu kiểm.

# P749–754 · Độ tự tin của sketch có chỉ ra cách sửa không?

Tham chiếu D với 83 lớp, 1.328 ảnh nguồn và 2.656 sketch. Giữ tất cả photo. Một cặp chỉ dùng trong chẩn đoán hậu kiểm. Từ điển 32.875, β=90. Khoảng 95% ghép theo lớp, 10.000 lượt seed 42. AP tham chiếu tính theo thứ tự dot, tách riêng khỏi chỉ số KD trên hai tập phát triển.

- [P749](results749.csv). Trong 513 cặp lệch hơn 20 điểm AP, độ đồng thuận 12 head theo hiệp phương sai text chọn đúng bản tốt hơn 43,47%. Entropy thấp chọn đúng 68,42%.
- [P750](results750.csv). Trên toàn bộ 1.328 cặp, bản entropy thấp hơn dẫn 8,789 điểm AP. Giữ thứ tự từ rồi tráo dãy xác suất giữa hai bản vẽ. Trung bình hai thứ tự thay đổi cho phần do thứ tự từ 7,943 [5,697, 10,269] và phần do dãy trọng số 0,846 [0,466, 1,246]. Lợi thế khi so cosine trực tiếp là 12,268. Đây là chênh lệch giữa hai đầu vào. Dùng duy nhất `p750fix.py` và `p750fix*.npz`. Lượt p750 lỗi gọi sort, p750v đọc nhầm cùng một bảng điểm. Cả hai bị loại.
- [P751](results751.csv). Trên cùng một sketch, chọn DD hoặc P376 bằng entropy đúng 53,05% [49,68, 56,53], kém DD 0,035 điểm. Độ tự tin chưa chỉ ra cách can thiệp.
- [P752](results752.csv) và [P753](results753.csv). Khi dùng nhãn để chọn phương án tốt trên bản vẽ kia, lợi thế so với bản khác nguồn cùng lớp là 0,141 [0,037, 0,240]. Các cặp có chênh lệch ít nhất 1 điểm ở cả hai bản đóng góp 0,141 điểm trên toàn mẫu.
- [P754](results754.csv). Trên 15 ảnh đúng khác nguồn, chênh lệch so với đối chứng là 0,132 / 0,130 / 0,119 / 0,139 theo thứ tự photo DD, natural, CLS và thông điệp attention. Không qua ngưỡng. Không chọn cách đọc theo entropy hoặc theo cặp.

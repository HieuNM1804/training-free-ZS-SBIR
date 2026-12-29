# P687–689 · Thứ tự từ và độ tập trung xác suất trên từng photo

Sketch DD cố định. Mẫu phát triển 1.000 và 840 sketch, gallery 17.100 và 12.552 photo giữ nguyên. Hai cách đọc photo dùng cùng 49 patch và cùng query cố định ở block 12. DD dùng thông điệp kèm CLS, bias và MLP. FP chỉ giữ thông điệp patch. Cùng một từ điển 32.875 token, beta 90, tích vô hướng. Chấm cả hai cut, bootstrap ghép cụm lớp 10.000 lần seed 42. Đối chứng từng truy vấn với P683. Không dùng TU.

[P687](results687.csv) thay thứ tự từ hoặc thay dãy xác suất đã sắp xếp của DD bằng FP. Trên Ext‑2 @200, chỉ đổi thứ tự mất 2,025 điểm, chỉ đổi dãy xác suất mất 2,561. Chênh +0,536 [−2,360, 2,826]. Không thể quy riêng cho thứ tự. Áp dụng lại đối chứng P354.

[P688](results688.csv) hai cách đọc chọn từ đầu khác nhau trên 9.357/17.100 và 7.322/12.552 photo. So với tráo chỉ báo một lần, chênh đóng góp FP @200 trên nhóm bất đồng là −0,851 và −1,487 điểm. Chỉ đổi dãy xác suất cho chênh −1,412 và −1,540. Chỉ đổi thứ tự cho chênh −0,153 và −0,162 với CI chứa 0. Đây là mối liên hệ, chưa loại trừ độ khó của ảnh.

[P689](results689.csv) ghép photo trong lớp theo hai xác suất lớn nhất ở cả DD lẫn FP. Giữ được 1.989 và 1.681 cặp, đại diện 21,26% và 22,96% số ảnh bất đồng. Chênh đóng góp khi chỉ thay dãy xác suất @200 còn −0,991 [−2,306, −0,025] và −0,645 [−1,796, +0,609]. Phạm vi ảnh đã thay đổi. Không so độ lớn như một tỷ lệ giải thích được. Loại theo [tiêu chí](p689.md). Ghép sau khi có đặc trưng, dùng nhãn photo để tạo nhóm đối chứng, không dùng trong truy hồi. CI điều kiện theo gallery và phép ghép đã cho.

Chạy report687.py, report688.py và report689.py với các NPZ. Mã GPU dùng cache abd630. P689 chấm mọi photo và chỉ hoán đổi cách đọc trên nhóm đã định. Không có phương pháp mới đủ điều kiện chấm toàn bộ truy vấn.

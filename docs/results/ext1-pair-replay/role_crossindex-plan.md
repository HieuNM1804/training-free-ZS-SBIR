# Ghép nguồn tăng nhờ một quy ước chỉ số chung hay nhờ từng ảnh?

19/12/2026 · Chẩn đoán tiếp [đảo dấu cấp lớp và cấp nguồn](role_addressclass.md) · `research/shared-competition-readout` trên `4922e206` · Kaggle T4 · Sketchy Ext‑1 phát triển. Đã biết kết quả hai đường chéo. Chưa biết hai cách đổi chéo. Không tạo ảnh hoặc gộp kết quả để truy hồi.

Gọi A,B là hai bảng hoán vị từng head seed 42 và 43 trong các nhóm đối xứng. Cả hai đều phá vỡ việc nhiều head cùng đọc một địa chỉ gốc, giữ mọi cặp attention và value. Dùng đúng hai bản này. Với mỗi thống kê F, đo

$$I=\tfrac12[(F_{AA}-F_{AB})+(F_{BB}-F_{BA})].$$

Chữ đầu là sketch. Mỗi vế có đúng một lần xuất hiện của mỗi phép gán ở mỗi miền. I triệt tiêu mọi ảnh hưởng cộng tính chỉ phụ thuộc vào lựa chọn ở một phía. Ở điểm tích vô hướng thô, tương phản này là nửa tích vô hướng giữa hai hiệu vector. Sau khi xếp hạng, nó còn chịu tác động phi tuyến của thứ tự. Tái dùng đường chéo đã xác minh, chấm AB và BA riêng trên đủ gallery 17.100 ảnh giữ trùng và 14.179 sketch.

Kiểm tra chênh thắng nguồn, mAP@all, mAP@200 và precision. CI95 bootstrap ghép theo cụm lớp 5.000 lần seed 42, giữ nguyên photo. Mốc O dùng R. Nếu dùng chéo mà lợi ích thắng nguồn so O vẫn dương qua CI thì bác bỏ việc phải có cùng bảng chỉ số để tăng phân biệt nguồn. Nếu ngay cả I về mAP cũng dương, cần tách tác động của việc có cách mã hóa chung khỏi tác động của đồng vị trí thật. Không xem hai seed như phân bố hoán vị, không chọn theo điểm. Đây là phép kiểm tra chẩn đoán, không dùng để đề xuất hoán vị cho truy hồi.

# P421 · Bỏ phiếu theo patch giữa hai từ liền hạng

Thử nghiệm chẩn đoán trên 40 sketch/lớp, 16 cặp từ liền hạng mỗi sketch. Chỉ giữ cặp có chênh lệch AP của hai từ cùng dấu và khác 0 ở hai nửa gallery P302. Mỗi sketch có trọng số bằng nhau. Việc xác định cặp và từ có AP cao hơn chỉ phục vụ chấm hậu kiểm. CI 95% ghép theo lớp 10.000 lượt seed 42.

|Nhóm cả bốn cách đọc trượt 32, có tên|Ext-1|Ext-2|
|---|---:|---:|
|Sketch có ít nhất một cặp|223/223|248/248|
|Cặp hợp lệ|3.479|3.287|
|Độ chính xác đa số 49 patch|48,94% [46,76, 51,09]|50,27% [47,94, 52,43]|
|Chênh với DD, điểm phần trăm|−1,43 [−4,70, 2,02]|−0,58 [−4,78, 3,05]|
|Chênh với tráo kênh|−0,74 [−1,85, 0,44]|+0,11 [−1,24, 1,38]|

Loại. Chưa có bằng chứng lấy đa số patch phân biệt được từ có AP cao hơn. Tín hiệu của cả danh sách từ ở P417 chưa chuyển thành quy tắc chọn đúng từng cặp. Đây là độ chính xác chẩn đoán, không phải mAP truy hồi. Chạy launch.py, fetch.py và report.py sau P302, P350, P376, P383, P394. Xem accuracy.csv.

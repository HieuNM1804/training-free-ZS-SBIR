# Ảnh có bằng chứng trải rộng có thể thua ở cả hai vai trò

18/12/2026 · Sketchy Ext‑1 phát triển · research/lexical-refinement-invariance trên e04f01ef · Tesla T4. [Thiết kế](refine_ambiguity-plan.md) · [GPU](../../../experiments/ext1_pair_replay/refine_ambiguity.py) · [Dữ liệu](refine_ambiguity.npz) · [CPU](../../../experiments/ext1_pair_replay/refine_ambiguity_report.py) · [Bảng số](refine_ambiguity.txt)

Theo [phân tích ảnh gây nhầm](refine_recurrence.md), mức ưu tiên 601 tên cũ H liên quan tới vị trí photo khi sketch hỏi lớp khác. Để giữ H gần như cố định, ghép photo cùng lớp, cùng ID đứng đầu trên 601 tên và cùng ID đầu trên 32.875 từ đơn, sau đó ghép liền kề theo H. Khi số lẻ dùng trung bình hai phương án ghép. Xét các cặp lệch H dưới 0,01. Hiệu H tuyệt đối trung bình 0,0022. Có 8.111 dòng cặp, tổng trọng số 5.287. Các điều kiện chỉ áp dụng sau khi chấm đủ gallery.

Với mỗi cặp, so bên có entropy W0 cao hơn với bên còn lại. Chi phí của một ảnh khi trả lời đúng lớp bằng tổng phần thiếu precision chia số dương của từng truy vấn cùng lớp. Khi là ảnh sai, chi phí là tổng 1/(m r) trên ảnh đúng hạng r mà nó vượt. Mỗi cách ghi nhận đều có tổng bằng 1−AP. Hai cột cuối quy chênh lệch chi phí về điểm mAP trên toàn benchmark cho 100 photo ở mỗi phía của các cặp. Đây là số mô tả, không phải mức tăng đạt được nếu chỉnh điểm.

| Điều kiện | Trường hợp bên phân tán gây nhầm thường hơn | Chênh mất ở vai trò đúng | Chênh mất ở vai trò sai |
|---|---:|---:|---:|
| z, ghép H |63,39%|+0,00101|+0,00809|
| z, bỏ ngưỡng H |63,81%|+0,00142|+0,00796|
| z, ghép H và xác suất đầu |57,00%|+0,00003|+0,00020|
| h, ghép H |64,82%|+0,00261|+0,01313|

Ở z, với mỗi lớp sketch khác lớp photo, so tần suất mỗi photo vượt ảnh đúng. Tỷ lệ bên entropy cao thắng phép so này là 63,39% [59,54, 66,65], hòa tính nửa. Phần tăng tổn thất ở vai trò đúng có CI95 [0,00005, 0,00193], vai trò sai [0,00436, 0,01233]. Hệ số hạ toàn ảnh có thể gây bất lợi khi ảnh đó là đáp án đúng. Thống kê quan sát chưa cho phép suy ra tác động của can thiệp.

Kiểm tra thêm ghép xác suất từ đầu lệch dưới 0,01 chỉ còn tổng trọng số 617 cặp. Cả hai chênh tổn thất có CI chứa 0. Phân tích này chưa tách được hiệu ứng của độ tin cậy từ đầu khỏi việc giảm số cặp và giảm chênh entropy. Xem phép đổi xấp xỉ giữ nguyên nội dung khác trong [kế hoạch tiếp](refine_swap-plan.md).

Bootstrap 25 lớp photo 5.000 lượt seed 42, cố định truy vấn. Sai số kiểm tổng 5,55 × 10⁻¹⁶. Điểm AP từng truy vấn khớp evaluator trong 4 × 10⁻⁷ trên thang 0–1. Lần chạy đầu dừng vì so tensor CPU và GPU khác thiết bị. Chuyển AP về CPU trước khi xác minh, không đổi cách chấm.

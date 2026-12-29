# P756–757 · Lỗi đến từ chính câu mô tả hay từ những từ còn lại?

[Khóa câu](plan.md) · [Bộ câu](bank.json) · [Chọn câu](pilot.csv) · [Tách tác động theo lớp](decomposition.csv) · [Phản ứng hai phía](response.csv) · [Đặt các câu vào cùng bảng](joint.csv) · [Thử cụm danh từ và ngữ cảnh](../P758/README.md)

Dùng riêng 601 tên Open Images. Dữ liệu P717 để chọn câu có 40 sketch mỗi lớp. Trong 16 cụm hành động và loại vật, 16/16 giảm AP lớp trên mẫu chọn khi chỉ sửa sketch. Khi cho phép sửa một hoặc cả hai phía, điểm cao nhất thuộc về sửa photo ở 6 lớp, 2 lớp giữ mặc định. Đối chứng `a familiar object` chỉ kiểm tra việc nối thêm một cụm, chưa khớp số token.

Mẫu kiểm tra phát triển P720 có 1.558 và 1.283 sketch tách nguồn khỏi mẫu chọn. Giữ toàn bộ 17.100 và 12.552 photo. Tái sử dụng mẫu đã phân tích nên không phải kiểm định độc lập. Có dùng nhãn chọn câu. Các kết quả không được tính vào mục tiêu zero-shot. Worker chỉ nhận một RGB/lần và đặc trưng từng ảnh gallery P630. Chấm dot của softmax 601 tên với hệ số 90, sketch natural, photo DD. Bootstrap theo lớp cho mAP. Bootstrap theo nguồn sketch trong mỗi lớp cho AP. Khoảng 95% chưa hiệu chỉnh nhiều kiểm định, cố định gallery. So với P721 sai khác AP mặc định lớn nhất dưới 0,007 điểm do chạy số học từng ảnh.

| mAP | Mặc định | Tất cả dài | Chọn câu | Thay đổi và khoảng 95% | Cụm chung |
|---|---:|---:|---:|---:|---:|
| Ext‑1 @all | 75,299 | 74,661 | 75,428 | +0,129 [−0,228, +0,696] | 75,389 |
| Ext‑2 @200 | 68,870 | 66,083 | 68,682 | −0,188 [−0,332, −0,043] | 68,955 |
## Phân rã mức giảm khi thay cả bảng 601 tên

Đo S cho câu ngắn, L cho câu dài, T khi đổi mỗi tên cần xét và C khi đổi 600 tên khác. Lấy trung bình tác động biên của mỗi nhóm ở cả hai thứ tự thay. Hai số cộng chính xác thành L − S. Đây là phân bổ theo hai nhóm can thiệp, không định vị nguyên nhân tới một layer.

| Lớp | Do câu của lớp | Do 600 câu khác | Tổng thay đổi AP |
|---|---:|---:|---:|
| window | −13,14 | −13,91 | −27,05 |
| skyscraper | −14,78 | −9,75 | −24,53 |
| snail | −16,03 | +2,86 | −13,17 |

Giữ nguyên câu `window` và chỉ sửa 600 tên khác, top 1 đúng phía sketch giảm từ 35 xuống 23 trên 66. Tỷ trọng softmax trung bình của đối thủ mạnh nhất tăng từ 0,154 lên 0,304. Ngược lại với `snail`, thay các câu còn lại tăng AP từ 80,96 lên 83,59. Không thể quy tất cả thiệt hại cho cùng một cơ chế.

Trường hợp `harp` tái lập P723. Giữ sketch `a drawing of a harp.` và dùng `a photo of the harp, a stringed instrument.`. Cả 68 sketch cải thiện, AP tăng 82,74 lên 88,17. Số ảnh đúng chọn harp ở top 1 tăng từ 398 lên 514, ảnh khác lớp chọn nhầm harp giảm từ 51 xuống 1. `dolphin` lại giảm 0,64 với `a photo of the dolphin leaping out of the water.`. Số ảnh đúng chọn dolphin giảm từ 356 xuống 140. Kết quả giữa hai lớp phản bác việc mặc định thêm chi tiết phía photo cho mọi tên.

Chạy lại với thư mục abd630 đã có P717 và P720. Dùng `build.py`, `transfer.py abd630 p756 launch` rồi `sequence.py` và `report.py` trong thư mục P756. Bản p756.py đã lưu là mã gốc đã gửi. P757 có thêm lưu thứ hạng sau chấm. Không trộn điểm hay xóa ảnh.

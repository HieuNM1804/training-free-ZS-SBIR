# Phải loại đúng đối thủ nào?

Hậu kiểm dùng nhãn như [lọc chung](SHARED_VOCABULARY_RESULTS.md). Từng lớp lấy từ đạt ≥50 AP trên A, xếp lớp theo tổng xác suất Q chia số từ như [P976](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/a9051386/image-text/P976/README.md). Giữ nguyên xác suất gốc, đo trên B rồi đảo chiều.

Giữ nhóm đúng, đúng cộng đối thủ đầu, đúng cộng lớp ngẫu nhiên khác seed 42, nhóm dự đoán đầu, hai nhóm dự đoán đầu. Đối chiếu P376 và hợp mọi nhóm. Tính tỷ lệ lỗi dự đoán cần sửa nếu chọn đều trong số lỗi để tăng 5 so P376. Nếu chỉ giữ thêm đối thủ mạnh đã mất mốc, ưu tiên phân biệt đối thủ thay vì tăng độ phủ.

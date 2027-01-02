# Attention có chọn patch kém hơn trên sketch?

Dùng [ảnh mẫu](SOURCE_TEST_RESULTS.md) và sketch tương ứng làm truy vấn riêng trên cùng tập `ext_`. Chỉ hậu kiểm, không đưa ảnh mẫu vào thuật toán. Mỗi nguồn một phiếu, bootstrap lớp 10.000 lần, seed 42.

Giữ Key, Value và photo FP. Dùng Query CLS gốc hoặc FP tại block cuối, chuẩn hóa trên 49 patch. Đo xác suất ưu tiên patch có AP cao hơn khi so mọi cặp khác AP, thêm đối chứng trong 12 patch gần FP. Đo mAP khi gộp thật, thay Query, chia đều và chọn patch đứng đầu.

Chỉ kết luận có dấu hiệu riêng của sketch nếu độ chính xác theo cặp thấp hơn trên cả hai split. Đối chiếu cả trường hợp gần bằng AP nền. [Tiền lệ](PATCH_COALITION_PROTOCOL.md).

# P277 · Precision trên ảnh chưa dùng để chọn từ

Giữ nguyên P274, tính thêm P@100 Ext-1 và P@200 Ext-2 trên nửa ảnh không tham gia chọn cột bằng AP, đổi hai vai rồi lấy trung bình. Tách biệt hoàn toàn khỏi điểm benchmark. Kiểm tra khớp toàn bộ AP của từng nửa với P274 và đo chênh precision so với Route với CI95 lớp. Đây là chẩn đoán có nhãn. Không dùng nhãn hay phần chia ảnh trong worker.

## Tổng kết

Đổi nửa gallery giữa chọn từ và đo precision tăng 8,43 điểm P@100 và 13,81 điểm P@200. Xem precision.csv. Thí nghiệm dùng nhãn, không phải kết quả benchmark.

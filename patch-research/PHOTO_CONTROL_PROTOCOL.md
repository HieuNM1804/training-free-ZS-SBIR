# Tín hiệu ở từ hay ở cả ảnh?

Sau [kiểm tra B](PHOTO_STABILITY_RESULTS.md), xét mọi cặp cùng từ và cùng nửa, chênh log xác suất ≤0,01 trên cả B và FP. Tách chiều chênh FP, cân bằng theo từ. Báo thêm 0,05 để kiểm tra cỡ mẫu. Giữ tiêu chí AP đơn, bỏ tên thật.

D là mức thay đổi log xác suất FP thấp nhất sau bỏ một liên kết. Đối chứng bằng trung vị D của 31 từ còn lại trên cùng photo và hiệu D trừ trung vị. Kiểm tra riêng hai từ kề hạng B trong cùng ảnh.

Chỉ thử D đặc thù từ nếu CI95 vượt 50% ở cả hai split. Nếu trung vị thắng, thử chính đại lượng cấp ảnh. [Nguồn](PHOTO_STABILITY_PROTOCOL.md).

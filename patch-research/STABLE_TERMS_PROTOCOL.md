# Khi P376 bỏ sót, sketch có còn từ hữu ích?

Mở rộng [P1085](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/a9051386/image-text/P1085/README.md) từ mẫu khó sang hai split đầy đủ. Cố định FP, P376, top 512 của Q và FP sketch. Từng từ xếp photo bằng xác suất B trước khi dùng nhãn.

Hậu kiểm. Tách đích hai nửa, bản giống pixel cùng nửa. Từ hữu ích nếu AP ≥50 ở cả hai. Đo độ phủ ở 32, 33–512 và lợi riêng của FP, cả khi bỏ tên thật. Chọn từ bằng AP nửa A, báo AP nửa B rồi đảo. Tách FP có hit nhưng P376 trắng, chiều ngược, trắng cả hai, AP dưới 50 và toàn tập. Không dùng để truy hồi.

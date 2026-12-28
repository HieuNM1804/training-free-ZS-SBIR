# P382 · Tách phần chung lớn nhất trong attention

Loại. Với 1.000 / 840 sketch pilot và toàn gallery, tách phần chung bằng min theo cột rồi chuẩn hóa cho 71,927 / 68,410 mAP. So với DD cùng mẫu chênh −4,496 [−5,907, −3,082] / −6,098 [−8,924, −3,395]. Vào top 32 thêm 8 / 8, mất 111 / 83, không cứu tên từ ngoài 512. Tăng tương phản riêng giảm 2,764 / 2,865. Đổi trung bình riêng giảm 1,241 / 1,297. Chỉ trừ không chia giảm 1,278 / 2,103. Chưa có cơ sở xóa phần chung. Không suy ra mọi phần chung đều hữu ích.

Chạy start382.py mass382a rồi measure.py. Seed 42, 10.000 lần bootstrap ghép cặp cụm lớp. DD từ cache khớp từng AP với P350. Độ lệch đặc trưng chạy lại dưới 8e−7. Giữ photo DD và toàn bộ ảnh trùng.

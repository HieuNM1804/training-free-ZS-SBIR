# Bằng chứng giữ được trong từng photo

[So sánh trong cùng ảnh](PHOTO_CONTROL_RESULTS.md) đạt 63,00 / 57,78%. Chưa đủ cơ sở dùng độ giảm làm điểm giữa hai ảnh. Xét [khối lượng chung](https://arxiv.org/abs/2309.08475) sau [bỏ liên kết](https://aclanthology.org/P19-1282/). [P382](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/a9051386/image-text/P382/README.md) xét attention.

Trên photo, lấy min của 50 xác suất FP từng từ gồm gốc và 49 lần bỏ một cạnh patch. Chia cho FP gốc được tỷ lệ giữ lại. Nhân B với tỷ lệ này rồi chuẩn hóa trong photo. Giữ Q. Không chọn ngưỡng từ.

So P376, FP cosine, Q × FP qua từ, min chuẩn hóa, tráo tỷ lệ, chỉ đổi thứ tự. Dừng nếu kém P376 hoặc cận chọn giữa hai bảng không đủ +5. [Điều kiện](GOAL.md).

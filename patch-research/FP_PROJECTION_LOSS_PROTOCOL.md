# Phép chiếu cuối bỏ mất tín hiệu truy hồi?

[IsoCLIP](https://arxiv.org/abs/2603.19862), [phản biện](https://arxiv.org/abs/2603.16100) và [đối chứng cũ](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/c39028c3/docs/results/projector-controls/results.md) cho các giải thích khác nhau. Xét thông điệp FP của mỗi ảnh ngay trước phép chiếu W, sau cân kênh.

N gồm 256 hướng trực giao với 512 cột W. Nối W với sN, s bằng căn trung bình bình phương 512 giá trị kỳ dị. Chấm một cosine. So FP, P376, riêng N, riêng không gian giữ lại bỏ co giãn, đủ 768 chiều và thay N bằng cơ sở ngẫu nhiên cùng chiều seed 42. Báo tỷ lệ năng lượng mất trên hai miền. Dừng nếu không +5 so FP trên mỗi split hoặc chưa hơn đối chứng ngẫu nhiên. [Điều kiện](GOAL.md).

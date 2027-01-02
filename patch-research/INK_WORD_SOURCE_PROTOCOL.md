# Từ hữu ích có được ô chứa nét ủng hộ?

[Phân rã](PATCH_COVARIANCE_RESULTS.md) và [đối chứng bão hòa](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/76c40fd0/docs/results/word-support-saturation/README.md). Bỏ hướng FP khỏi từng đóng góp sketch. Cộng phần dư tại ô có pixel xám <128. Chiếu lên từng từ. So FP, value bỏ attention, tráo vị trí, đảo chỉ số ô giữ bán kính.

Hậu kiểm [hai nửa](STABLE_TERMS_PROTOCOL.md). Từ hữu ích có AP ≥50 cho lớp đúng ở cả hai nửa. Đối thủ đạt vậy cho lớp khác. So hai từ kề hạng Q trong top 32, cân bằng chiều đúng trước và sau trong từng sketch. Tách 33–512 và nhóm P376 dưới 50 AP. Chỉ phát triển nếu trên 50% và hơn FP cùng đối chứng vị trí với CI95 dương trên cả hai split. Không suy diễn nhãn nền.

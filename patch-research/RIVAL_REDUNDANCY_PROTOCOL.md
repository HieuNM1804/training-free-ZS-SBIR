# Các từ cùng ủng hộ một lớp sai có lặp lại một chi tiết?

Theo [đối chứng](TAIL_SPECIFICITY_RESULTS.md), [P309](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/a9051386/image-text/P309/README.md) và [k-DPP](https://icml.cc/2011/papers/611_icmlpaper.pdf), đo cosine bình phương giữa hai bản đồ 49 đóng góp FP của từ sau bỏ trục FP. Trong từng khối 32 hạng từ 33–512 cần ≥2 từ đúng và ≥2 từ đối thủ. Loại mọi tên lớp. Cân đều cặp, khối, sketch.

Trên sketch có đối thủ thắng ổn định, so độ lặp của đối thủ trừ lớp đúng. Giữ nguyên từng cặp từ, thay bản đồ bằng sketch khác nguồn cùng lớp hoặc khác lớp, seed 42. Chỉ phát triển nếu chênh dương và hơn cả hai đối chứng với CI95 dương cả hai split. Chỉ dùng sketch khác trong hậu kiểm.

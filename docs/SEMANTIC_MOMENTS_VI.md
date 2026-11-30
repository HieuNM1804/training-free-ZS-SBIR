# Text prototype không thể mặc nhiên thay cho trung bình ảnh

Đây là chẩn đoán một giả thuyết phân phối, chưa phải method retrieval hoặc tái lập Frolic. Chưa có cải thiện mAP từ thí nghiệm này.

Với embedding ảnh và text đã chuẩn hóa đơn vị, ma trận moment bậc hai của mỗi bên đều có trace bằng 1. Do đó hiệu `E[xxᵀ] − Σ π_c z_c z_cᵀ` có trace 0 với mọi prior lồi. Ma trận này chỉ có thể là covariance bán xác định dương nếu nó bằng 0. Việc dùng trực tiếp các hướng text đơn vị làm trung bình thành phần Gaussian vì vậy cần giả thiết bổ sung về độ dài và phân phối.

Trên gallery đầy đủ Ext-1/Ext-2, trị riêng nhỏ nhất của hiệu moment là −0,724885 / −0,726013. Trừ mean của từng miền vẫn để lại 192 / 206 trị riêng âm dưới −1e-10. Covariance dùng trung bình ảnh thật theo nhãn là PSD; đối chiếu trực tiếp bằng residual trong từng lớp sai số tối đa 6,22e-16. Nhãn chỉ dùng cho đối chứng chẩn đoán này.

Nếu đặt covariance bằng `C_image − ρ² C_text`, cận khả thi chính xác là `ρ ≤ 1 / sqrt(λ_max(C_image^−1/2 C_text C_image^−1/2))` khi C_image xác định dương. Cache FP32 vừa khôi phục cho cận khoảng 0,0367954 / 0,0346159. Bộ kiểm chứng dùng Cholesky và vector Rayleigh độc lập: giảm ρ 1% cho ma trận PSD, tăng 1% cho một hướng có phương sai âm. Cận nhạy với các trị riêng rất nhỏ; không diễn giải các số này thành thước đo khả năng retrieval hay tham số tốt cho method.

Phiên Kaggle cũ đã mất thư mục làm việc trước khi export kiểm chứng. Bằng chứng authoritative ở đây được tính lại trên phiên Kaggle offline mới, cùng checkpoint B/32, FP32 encoder, FP64 moment, hai T4; cache và thứ tự ảnh được dựng lại. Kết quả cũ có cận 0,0402/0,0382 không được trộn với báo cáo mới. Không gradient, training hoặc thay tham số.

[Frolic, NeurIPS 2024](https://arxiv.org/html/2410.19294v1) là nguồn gợi ý kiểm tra moment. Tuy nhiên [mã công khai](https://github.com/zhuhsingyuu/Frolic/blob/main/main_zeroshot.py) hiện dùng diagonal covariance shrinkage trên tập feature ảnh và prompt, kết hợp InMaP và hiệu chỉnh prior. Chẩn đoán này không kiểm chứng toàn pipeline đó và không bác bỏ hiệu quả công bố của Frolic. Chỉ sửa covariance hoặc whitening cũng chưa tạo methodological novelty cho mục tiêu đang theo đuổi.

[Kết quả và nguồn đã chạy](results/semantic-moments/remote-snapshot/) · [Kiểm chứng](results/semantic-moments/remote-snapshot/verification.json). Archive SHA-256: `a74d9a992e5ad6603637217dd97c4860302a41a7d4b1b55580e1d66a0e32de29`.

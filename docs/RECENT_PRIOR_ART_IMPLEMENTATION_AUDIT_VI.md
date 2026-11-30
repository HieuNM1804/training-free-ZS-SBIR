# Đối chiếu paper và implementation trước khi thử tiếp

Mục tiêu method mới vẫn chưa đạt. Các đối chứng có điểm tốt nhất đã kiểm chứng full là DualPrompt+donor64 **80,834/76,513/78,397** và WaffleCLIP+donor64 **80,341/75,873/79,284**. Chúng có novelty thấp; không chọn cấu hình khác nhau cho từng benchmark để tuyên bố đạt mục tiêu. [Ablation full](TWO_MECHANISM_RESULTS_VI.md)

## CalibCLIP

[Paper](https://arxiv.org/abs/2510.05586) trình bày contextual calibration training-free. Repository hiện tại ở [commit 83d4a4787f43085cf08a1c3f02dc03ea6a688387](https://github.com/kane2kang/CalibCLIP/commit/83d4a4787f43085cf08a1c3f02dc03ea6a688387). `cve.py` khởi tạo context projection và sigmoid gate bằng `nn.Linear`. `calibclip.py` đóng băng CLIP, khởi tạo CVE/DCC riêng và có đường tải trọng số CVE/DCC tùy chọn; nếu không có, dùng khởi tạo mặc định.

Đây chưa phải bằng chứng rằng paper bắt buộc training. Nhưng hai file đã đọc không xác lập cách thu được trọng số của các module mới tương ứng với kết quả training-free trong paper. Không dùng trọng số khởi tạo ngẫu nhiên để tuyên bố tái lập, không tự huấn luyện chúng. Chưa chạy CalibCLIP. SHA-256 source đã đọc: cve.py `ccbd08f438e54236f49d4dfa710a728589b90a1f13583a25a09ba6cc7d40d66b`; calibclip.py `79044487c2194fd98269ea146dc5928d804326dfd1bbd37143ff5fef7b227382`.

## SCMax

[Paper](https://arxiv.org/abs/2511.09211), [demo tác giả](https://github.com/ljz441/2026-AAAI-SCMax/blob/main/demo.py). Mã demo pretrain autoencoder và cập nhật feature bằng optimizer, gọi backward/step. Không chạy pipeline này vì người dùng cấm gradient/training. Parameter-free không có nghĩa training-free. SHA-256 demo đã đọc: `e60a918b02514d5f2af613c874a63f6255e9b8892835c319ef86903dffee85a9`.

## Các đối chứng đã hoàn tất

FINCH có gain pilot nhưng mức phân cấp không chuyển ổn định sang TU; đã kiểm chứng với hàm tác giả và ghi rõ hành vi CSR explicit-zero. Bayesian categorical cut suy biến về root với chứng minh đại số. Spherical cut với concentration cố định làm mất nhóm sketch. Radial Embeddings không cải thiện nhận diện ảnh nguồn nhất quán. Bipartite closure chưa vượt FINCH level0 ổn định. Các kết quả này đều là prior-art adaptations hoặc chẩn đoán, không phải contribution mới.

Mọi thực nghiệm chạy trên Kaggle offline, CLIP B/32 không cập nhật tham số; local chỉ đọc/viết nguồn, chuyển file, hash và Git. Artifact, kiểm chứng và lý do dừng từng hướng đã lưu trong các tài liệu kết quả tương ứng. Chưa có method được chọn đủ novelty, scientific hypothesis đã xác nhận và ablation đạt yêu cầu. Goal giữ active; chưa có cơ sở đánh dấu hoàn tất hoặc blocked.

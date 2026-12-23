# Kiểm tra phương sai theo tên trước khi can thiệp

23/12/2026 · `research/visual-response-variance` từ `4922e206`, Ext‑1 phát triển, 2 T4. [CLIP](https://proceedings.mlr.press/v139/radford21a.html) đối chiếu hướng tên với đầu ra phép chiếu ảnh. [Đối chứng xóa tên](role_addrutility.md) cho thấy có thể đo lợi ích từng tên bằng AP. Kiểm tra xem bản thân phép chiếu có ưu tiên các tên vô ích khi logit tương đương.

Với một đầu đọc có vector hiệu dụng tᵢ, đặt wᵢ = tᵢ trừ trung bình trên cùng từ điển. Đặt L = H diag(γ) P, H trừ trung bình kênh, P là phép chiếu ảnh. Khi phần dư ngay trước affine cuối đẳng hướng trên mặt cầu LayerNorm, độ lệch chuẩn của tử số logit sau trừ trung bình từ tỷ lệ với ||Lwᵢ||. Không mô phỏng hay suy ra phân bố ảnh thật. Đối chứng dùng ||wᵢ||, chuẩn câu thô, cosine hai câu và hoán vị cố định seed 42. B1 dùng đầu đọc hiệu dụng sau khử miền và co giãn. Z dùng đúng 32.875 tên riêng. Chỉ đọc kết quả truy hồi sau khi tính các đại lượng trên.

Dự báo tên dễ kích hoạt hơn có chi phí xóa thấp hơn hai tên kề khi nội suy theo logit, kiểm tra 2–32 trên toàn Ext‑1 bằng dấu, AP có trọng số và bootstrap lớp 5.000 lần seed 42. Đo riêng hạng 2–10 và 11–32. Nếu không tích cực ổn định so với chuẩn văn bản và hoán vị thì không phát triển phép khử phương sai. Giới hạn kết luận ở đầu đọc sketch. Không dùng tên lớp test chọn từ.

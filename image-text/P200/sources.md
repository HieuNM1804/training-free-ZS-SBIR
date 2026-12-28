# P200 · Phép đọc theo vị trí và tiền lệ

Đối chiếu bản gốc ngày 26/12/2026. Truy vấn gồm CLIP patch contributions, training free sketch retrieval, CLIP semantic vocabulary, dense labels và token-wise interaction. Tra cứu web trả rỗng trong phiên này. Đã kiểm tra các PDF arXiv trực tiếp. Phạm vi đối chiếu còn hạn chế. Tính mới chưa xác lập.

| Tiền lệ | Cơ chế, giới hạn và đối chứng |
|---|---|
| [MaskCLIP v2](https://arxiv.org/abs/2112.01071v2), tr. 5–8 | Dùng value ở đầu ra attention để đọc ngữ nghĩa tại từng vùng. Phân đoạn hỗ trợ tính khả dụng của thông tin cục bộ. Một vùng mô tả đúng chưa đủ để truy hồi mọi ảnh cùng lớp. So với Global và Visual. |
| [ClearCLIP v1](https://arxiv.org/abs/2407.12442v1), mục 3 | Tách residual và attention cho suy luận dày đặc. Độ nhiễu của token patch chưa chứng minh cần bỏ CLS khi tính AP ảnh. P200 giữ residual và MLP cuối ở cả Global và Local. |
| [FILIP v1](https://arxiv.org/abs/2111.07783v1), tr. 4, công thức 3 | Lấy cực đại tương tác token rồi lấy trung bình trong huấn luyện đối sánh. P200 chỉ có một vector mỗi ảnh. Thông tin về nhiều vùng mất trước lúc so hai ảnh. |

Nguồn phép tính trực tiếp là fixed-prefix 49 vị trí từ thí nghiệm nội bộ và tài nguyên một từ điển từ side-fp49-b1-z. Một nguồn 32.875 token gốc, hai mẫu cố định theo miền. ID theo thứ tự tăng, SHA256 int32 little-endian `22e4f24767b88e589f5a73ec4f0cc20f77cb342944b4ac068d171bd99ac6111c`. Căn của xác suất và cosine cho hệ số Bhattacharyya quen thuộc. Các bài trên dùng để đối chiếu.

Đề xuất kiểm tra vị trí chung giữa các head. Với α_hi và v_hi, đặt m_h = Σ_i α_hi v_hi, r_i = mean_h α_hi. Ghi y_hi = m_h + (α_hi/r_i)(v_hi−m_h). Do Σ_i r_i y_hi = m_h, mọi phép đọc affine trước khi lấy trung bình đều trả về cùng giá trị. Phần khác phải đi qua phi tuyến. Nếu mọi head chia sẻ attention thì y_hi = v_hi. Nếu cộng hằng số vào value của một head thì y chỉ dịch đúng hằng số đó. Origin bỏ phép trừ tâm nhưng vẫn giữ trung bình, mất tính chất dịch. Perm giữ nguyên từng cặp attention và value, phá sự đồng vị trí giữa các head và có thể đổi r. Do đó riêng Perm chưa cô lập được hiệu ứng hình học. Xem plan.md và các đối chứng trước khi diễn giải.

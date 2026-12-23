# Thay tập từ bằng kiểm định mạo từ

18/12/2026 · Sketchy Ext‑1 phát triển · research/article-slot-support trên e04f01ef · T4. [Kế hoạch](slot_support-plan.md) · [Mã](../../../experiments/ext1_pair_replay/slot_support.py) · [Đầu ra](slot_support.npz) · [Tái lập](../../../experiments/ext1_pair_replay/slot_support_report.py) · [Kết quả](slot_support.txt)

Trong không gian text đóng băng, lấy hiệu khi đổi a thành the nhưng giữ drawing. Đo hình chiếu của hiệu lên chênh lệch đáp ứng trung bình giữa 246 cụm từ công khai và 32.875 từ đơn của CLIP. Sàng lọc trước khi xử lý ảnh bằng phân vị 5% của 355 tên đơn thuộc danh sách công khai. Giữ 5.366 từ, gồm 339/355 tên đã biết. Tập từ này dùng chung cho hai miền, mỗi ảnh được mã hóa độc lập với đúng một template như W0. Không có prior từ [thử nghiệm D](role_prior.md), không thay score hay chọn lớp.

| So với | Chênh mAP toàn tập | CI95 | Lớp tăng |
|---|---:|---:|---:|
| B1 |+8,068|[3,977, 12,911]|20/25|
| B1 × W0 |+2,203|[−1,535, 7,217]|7/25|
| W0 |+2,283|[−2,055, 8,007]|8/25|
| N |+1,769|[−0,551, 3,628]|18/25|

**Loại dù đạt 76,870 mAP và 79,728 P@100.** Tăng ở 2/17 lớp có từ phổ biến nhất trùng giữa sketch và photo ở W0. Trên nhóm này, giảm 1,431 [0,117, 2,609] điểm so với B1 × W0. Ở nhóm 8 lớp còn lại, tăng 10,023 [−1,151, 24,281]. Bootstrap 5.000 mẫu theo 25 lớp seed 42. Không tinh chỉnh ngưỡng. Kết quả không ủng hộ việc dùng riêng ngữ pháp để giải quyết song song vấn đề từ thiếu và sự cạnh tranh giữa các tên.

Lần chạy đầu dừng trước chấm vì kiểm tra cứng token dấu chấm. OpenAI CLIP gộp dấu đóng ngoặc và dấu chấm ở một số cụm từ. Bản chấm giữ nguyên chuỗi tokenizer, xác nhận cả hai kiểu kết câu. Sai số tối đa của vector câu chuẩn từ đơn khi bỏ padding sau EOS là 1,35 × 10⁻⁶. Phép chiếu trung bình và quy tắc phân vị đã thay đổi đồng thời so với D, nên không gán chênh lệch 0,351 điểm giữa hai phương pháp cho một yếu tố cụ thể.

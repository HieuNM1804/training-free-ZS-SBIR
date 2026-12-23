# Ước lượng bằng kỳ vọng của nhánh attention và MLP thất bại

[Kế hoạch](write_mean-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/write_mean.py) · [Mã CPU](../../../experiments/ext1_pair_replay/write_mean_report.py) · [Bảng kết quả](write_mean.txt) · [NPZ](write_mean.npz)

Ext‑1 phát triển, T4, mô hình và phiên bản như kế hoạch. Đích U là trung bình ngoài nguồn, cân bằng lớp và nguồn, của thông điệp đọc đều trên 49 patch chia cho chuẩn của thông điệp có attention. Với dự báo bằng 0 làm đơn vị, sai số bình phương thay đổi điểm photo như sau.

| Phương án | Toàn bộ | Giữa lớp | Trong lớp |
|---|---:|---:|---:|
| Ô phẳng của chính ảnh |0,393|0,620|0,246|
| Tổng kỳ vọng theo trọng số |32,413|37,191|29,299|
| Hệ số lý tưởng cho tổng và bias cuối |0,492|0,580|0,418|
| Hệ số lý tưởng cho 25 hướng |0,238|≈0|0,274|
| Hệ số lý tưởng cho 25 hướng ngẫu nhiên |0,523|≈0|0,618|

**Loại trước MVP.** Kể cả biết hệ số riêng cho tổng và bias, sai số toàn bộ và trong lớp cao hơn dùng ô phẳng. Mọi cận dùng hệ số lý tưởng được tính riêng theo metric, cần biết đích. Sau khi trừ tâm, 25 vector trung bình lớp có hạng tối đa 24. Lấy 25 hướng tự do có thể khớp hoàn hảo thành phần này kể cả với hướng ngẫu nhiên. Không dùng kết quả khớp đó làm bằng chứng giữ ngữ nghĩa hoặc dự báo mAP. Ước lượng giả định token đẳng hướng và địa chỉ độc lập nội dung, chưa tách riêng được sai số do từng giả định.

Sai số phục hồi đầu đọc 1,64 × 10⁻⁷. Chênh tương đối lớn nhất của tích phân ở 64 và 128 điểm bằng 1,46 × 10⁻⁴. So với đường attention viết tường minh trong blank_path, sai số bình phương của mốc ô phẳng khác tối đa 1,45 × 10⁻⁸. Sau khi 6/14.179 dòng vượt dung sai ban đầu, giữ atol 10⁻⁸, đổi rtol từ 10⁻⁷ sang 10⁻⁵, kiểm tra thêm sai số tuyệt đối trung bình dưới 10⁻⁹. Không thay điều kiện nghiên cứu.

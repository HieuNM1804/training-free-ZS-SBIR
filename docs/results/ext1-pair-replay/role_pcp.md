# Khi giảm thành phần CLS dao động theo patch, mAP có tăng không?

22/12/2026 · `research/patch-conditional-precision` từ `4922e206` · Kaggle T4 0, 1 · [Thiết kế](role_pcp-plan.md) · [B1](../../../experiments/ext1_pair_replay/role_bpcp.py) · [Z](../../../experiments/ext1_pair_replay/role_npcp.py) · [Đối chiếu](../../../experiments/ext1_pair_replay/role_pcp_report.py) · [Số liệu](role_pcp.txt).

Loại MVP trên cả hai baseline. Ext‑1 phát triển, đủ 14.179 sketch và 17.100 photo. Một phép biến đổi từng sketch từ 49 lần đọc trạng thái block 12 trước tra từ. Giữ nguyên photo, từ điển riêng và cách chấm. Không chọn tham số từ điểm. Giải hệ 49 chiều trên CPU Kaggle vì thư viện GPU báo lỗi trước khi chấm, các bước CLIP vẫn trên T4. Góc quay trung vị 5,39°, phân vị 10–90% từ 3,12° tới 7,91°. Sai số phương trình dưới 2e−15, tái lập mAP từng truy vấn gốc chính xác ở cả hai baseline.

| mAP@all | Gốc | Giảm phương sai cao | Đổi chiều cùng góc | Δ so gốc, CI95 ghép theo lớp | Lớp tăng |
|---|---:|---:|---:|---:|---:|
| B1 |68,803|69,000|67,864|+0,197 [−0,183, 0,608]|14/25|
| Z |75,101|75,148|74,248|+0,047 [−0,367, 0,489]|15/25|

Đổi chiều kém hơn can thiệp 1,136 và 0,901 điểm. Tuy nhiên so trực tiếp với baseline, 7.436 sketch B1 và 7.669 sketch Z giảm AP. Khác biệt với đối chứng đảo chiều chưa đủ chứng minh nhiễu theo vị trí là nguyên nhân chính.

## Phân tích bổ sung sau khi chấm

Nếu biết AP thật để chọn giữa gốc và can thiệp cho từng sketch, trần của lựa chọn nhị phân chỉ +1,036 B1 và +0,945 Z. Kể cả thêm đối chứng đảo chiều vào lựa chọn hậu nghiệm thì trần là +1,636 và +1,552. Đây là trung bình cực đại AP theo từng truy vấn trên gallery này. Không dùng nhãn cho suy luận. Kết quả loại việc xây thêm bộ chọn giữa hai vector đã đo. Không khái quát trần này cho các phép đọc khác hoặc đợt đánh giá độc lập.

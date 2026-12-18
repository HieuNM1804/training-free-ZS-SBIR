# Chấm cấu hình z đã khóa trên Sketchy Ext‑2 và TU‑Berlin

18/12/2026 · `research/locked-z-transfer` · `744040d5371275bb41c2b3291ead1b36227cc8ce` · Hai Tesla T4 Kaggle, mỗi GPU chạy một bộ. [Cấu hình](../../../experiments/z_transfer/lock.json) · [Suy luận](../../../experiments/z_transfer/transfer.py) · [Kiểm tra](../../../experiments/z_transfer/report.py) · [Ext‑2](sketchy_2.json) · [TU](tuberlin.json) · [Ext‑1 lưu từ trước](../ext1-pair-replay/role_rgb_api.npz) · [Đối chứng](../fixed-prefix-routing/contrasts.md).

| Giao thức | Sketch / photo | z mAP | Precision | B1 mAP | B1 × W₀ mAP | Δ B1 | Δ tích | Δ hệ 4.096 seen |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ext‑1 phát triển, all, P@100 |14.179 / 17.100|78,014|80,176|68,803|74,668|+9,211|+3,346|+0,974|
| Ext‑2, 200, P@200 |12.694 / 12.552|74,430|73,004|69,727|72,256|+4,703|+2,174|−1,305|
| TU‑Berlin, all, P@100 |2.130 / 27.262|74,288|76,238|69,996|73,582|+4,292|+0,706|−0,548|
| Trung bình đều | |75,577| |69,509|73,502|+6,069|+2,075|−0,293|

Cấu hình z dùng một vector từ CLS của OpenAI CLIP ViT‑B/32 khóa, 601 tên công khai và 32.520 token bổ sung. Dùng cùng prompt riêng từng miền như trên Ext‑1. Trích từng ảnh RGB độc lập. Một tích vô hướng. Không ảnh seen, augmentation, cộng nhánh, reranking hoặc thống kê gallery. B1 gốc giữ k=601, β=30. Chênh so với B1 gồm cả thay đổi tài nguyên từ vựng. Các đối chứng dùng kết quả lưu, không chấm lại trong đợt này.

Danh sách đầy đủ gồm cả bản trùng khớp SHA‑256 của baseline. Sau khi chấm, evaluator chuẩn và bản vector hóa chênh tối đa 2,3842 × 10⁻⁷ trên từng truy vấn ở cả hai bộ. Hai tệp chỉ chứa số tổng hợp và thông tin tái lập. Không dùng chúng để phát triển hoặc điều chỉnh. Trung bình bao gồm Ext‑1 đã dùng để phát triển. Hai giao thức Sketchy cùng nguồn dữ liệu. Không suy ra ý nghĩa thống kê từ ba điểm trung bình.

Từ thư mục gốc, chạy `python -X utf8 experiments/z_transfer/report.py` để kiểm tra. Trên Kaggle với thư mục `results` trống và hai dataset đúng đường dẫn, chạy `python -m experiments.z_transfer.transfer sketchy_2` hoặc thay đối số bằng `tuberlin`. Kết quả nằm trong `results/locked-z-<split>.json`.

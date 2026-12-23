# Từ ở ngoài nhóm không dự báo đủ tốt tầm quan trọng của nhóm

22/12/2026 · Sketchy Ext‑1 phát triển · 14.179 sketch, 17.100 photo · [Đăng ký](role_blindrel-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_bblindrel.py) · [CPU](../../../experiments/ext1_pair_replay/role_blindrel_report.py) · [Kết quả](role_blindrel.txt) · [B1 và W₀](role_bblindrel.npz) · [Z](role_nblindrel.npz)

Đo mức giảm mAP khi bỏ nhóm được dự báo quan trọng nhất khỏi sketch. Mỗi phân hoạch có 16 nhóm. Dự đoán gián tiếp bằng tương quan với các mốc văn bản ở ngoài nhóm. Dùng đồng thời hai phân hoạch để ước lượng, chấm từng lượt riêng. Mã GPU thay logit nhóm đích bằng NaN trên 32 hàng để kiểm tra và so với phép tính trực tiếp trên 8 tên. Đây là kiểm tra dự báo tầm quan trọng theo nhóm. Mỗi dự báo có thể nhìn các nhóm khác và các nhóm khác cũng có thể nhìn nhóm đó.

| Hệ | Chọn theo logit | Giấu nhóm | Hiệu ghép và CI 95% | Đảo mốc |
|---|---:|---:|---:|---:|
| B1 |7,76|1,15|−6,61 [−11,66, −2,80]|0,57|
| W₀ |20,00|5,74|−14,25 [−20,16, −8,89]|1,11|
| Z |4,63|1,39|−3,23 [−5,07, −1,64]|0,74|

Bác bỏ theo kế hoạch. Trên Z xác suất chọn nhóm có mức giảm lớn nhất là 7,54% so với 32,64% khi chọn trực tiếp. Chênh giảm AP so với hoán vị chỉ 0,66 [−0,37, 1,81]. Không chuyển dự báo này thành phương pháp. Bootstrap theo 25 lớp 5.000 lần, seed 42. [Đối chứng nguồn và cận](role_blindlimit.md).

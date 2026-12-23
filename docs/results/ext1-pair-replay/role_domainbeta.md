# Độ dịch ở từng miền

| Hệ | Không β | Chỉ sketch | Chỉ photo | CLIP gốc |
|---|---:|---:|---:|---:|
| B1 |68,408|68,442|68,587|68,803|
| W₀ |51,224|67,530|67,638|74,587|
| Z |33,746|64,660|63,790|75,101|

Giữ β sketch, khôi phục β photo tăng 7,058 điểm trên W₀ dù số tên thắng hiệu dụng ở photo giảm. Z tăng 10,441 điểm nhưng AUC nguồn trong lớp đổi −0,584 [−2,258, +1,061]. Mức tăng ở đây đo phần mất đi khi can thiệp vào mô hình gốc.

23/12/2026 · research/last-affine-factors · 4922e206 · Ext‑1 phát triển · 2 T4 và phân tích CPU · [Thiết kế](role_domainbeta-plan.md) · [Bảng](role_domainbeta.txt) · [CPU](../../../experiments/ext1_pair_replay/role_domainbeta_report.py)

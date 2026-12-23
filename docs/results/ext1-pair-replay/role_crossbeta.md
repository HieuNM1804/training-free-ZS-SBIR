# Tương tác giữa đầu đọc và β của LayerNorm phía photo

23/12/2026 · research/last-affine-factors trên 4922e206 · 2 T4 · [Thiết kế](role_crossbeta-plan.md) · [Bảng](role_crossbeta.txt) · [CPU](../../../experiments/ext1_pair_replay/role_crossbeta_report.py)

| Sketch | β photo | Photo B1 | Photo W₀ | Chênh |
|---|---|---:|---:|---:|
| B1 | bỏ |68,442|64,058|−4,384|
| B1 | gốc |68,803|71,810|+3,008|
| W₀ | bỏ |68,836|67,530|−1,307|
| W₀ | gốc |68,951|74,587|+5,637|

Hiệu kép +7,392 [5,188,9,631] và +6,944 [4,670,9,660]. Chênh giữa hai hiệu kép −0,448 [−2,436,1,721]. AP gốc từng truy vấn khớp đối chứng 601 tên. Đầu đọc khác cả cơ sở và phi tuyến. Đây là mức phụ thuộc vào một tham số đóng băng. Không dùng hàng bỏ β làm baseline.
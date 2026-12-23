# Lỗi của R đối xứng trên Sketchy Ext‑1 phát triển

18/12/2026 · `research/radial-patch-moment` trên `e04f01ef` · Tesla T4. [MVP](radial.md) · [Kế hoạch](radial_loss-plan.md) · [GPU](../../../experiments/ext1_pair_replay/radial_loss.py) · [CPU](../../../experiments/ext1_pair_replay/radial_loss_report.py) · [Dữ liệu](radial_loss.npz) · [Số liệu](radial_loss.txt)

Với mỗi ảnh đúng ở hạng r, mỗi ảnh sai đứng trước nó nhận chi phí 1/(r × số ảnh đúng). Tổng từng truy vấn khớp 1−AP với sai số tối đa 2,01 × 10⁻⁷. Lấy mẫu cặp theo chi phí, 2.048 lần mỗi sketch cho từng seed 42, 43. Giữ cặp ảnh và thay truy vấn. Mỗi lần chọn ngẫu nhiên một bản vẽ lại cùng nguồn, không gồm sketch đang xét. Phân rã 27,474 điểm mất, bootstrap ghép 25 lớp, 5.000 lượt, seed 42.

| Kết quả thay truy vấn | Điểm mAP mất | Khoảng 95% |
|---|---:|---:|
| Ảnh nguồn vẫn xếp sai | 2,333 | 1,424–3,386 |
| Ảnh nguồn xếp đúng, bản vẽ lại sai | 7,149 | 5,400–8,991 |
| Ảnh nguồn và bản vẽ lại đều đúng | 17,987 | 14,895–21,234 |
| Thiếu bản vẽ lại | 0,005 | 0–0,017 |

Ba cặp lớp âm lớn nhất theo chi phí chính xác là camel → horse (1,032), rifle → scissors (0,586), squirrel → teddy_bear (0,571). Cả ba cộng lại 2,190 điểm. Khi bản vẽ khác nguồn cùng lớp cũng phải sửa được lỗi, phần 17,987 còn 15,225. Đây là độ nhạy theo truy vấn trên cặp đã chọn vì bị xếp sai. Không thể coi đó là lượng mAP có thể thu hồi hoặc bằng chứng chất lượng nét vẽ gây lỗi.

## Phân tích bổ sung

Khi lấy ngẫu nhiên một đơn vị chi phí của bản vẽ đối chứng, tỷ lệ trùng lớp gây lỗi với truy vấn là 16,75% cùng nguồn và 15,12% khác nguồn cùng lớp. Trên 35.852 cặp vẽ cùng nguồn, R và B1 đồng thuận 95,19% [94,21, 96,07] về bản vẽ nào có AP cao hơn, khi cân theo độ chênh AP của R và cân đều nguồn trước khi nhân chênh lệch. Đây là tỷ lệ có trọng số.

R tăng 3,723 điểm so B1. Ba lớp bell, volcano, windmill đóng góp 3,746 điểm, 22 lớp còn lại đóng góp ròng −0,023 trên mẫu số toàn tập. R kém W0 2,062 và kém tích B1 × W0 2,142 điểm. Mọi truy vấn và photo vẫn ở nguyên trong kết quả. Không dùng các đối chứng để fusion.

[Đối chứng không chọn theo lỗi, cân đều nguồn](radial_pair.md) cho đồng thuận 82,53% với B1.

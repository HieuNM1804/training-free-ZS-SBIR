# Phương sai patch giúp phân lớp nhưng làm khó ghép đúng nguồn

[Kế hoạch](mass_path-plan.md) · [Mã trên T4](../../../experiments/ext1_pair_replay/mass_path.py) · [Dữ liệu](mass_path.npz) · [Kiểm tra CPU](../../../experiments/ext1_pair_replay/mass_path_report.py) · [Bảng đầy đủ](mass_path.txt)

17/12/2026, `research/conditional-patch-moment`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Sketchy Ext‑1 phát triển, ViT‑B/32 đóng băng trên Tesla T4. Cùng 14.179 sketch và 17.100 photo, giữ bản trùng. [Ghép hai cặp trong lớp](mass_pairs.md) dùng 123.750 cặp nguồn, 4.014.710 tổ hợp bản vẽ. Bootstrap ghép 5.000 lần theo 25 lớp, seed 42, gallery cố định. Các đường dùng cùng dữ liệu.

## Đại lượng thay đổi

Cho bᵢ là khối lượng attention trung bình qua head, xᵢ là đóng góp patch chia cho bᵢ và μ = Σ bᵢxᵢ. Trước căn có dấu, C = Σ bᵢxᵢxᵢᵀ = μμᵀ + Cov_b(x). Với photo g đơn vị, thứ tự do gᵀCg quyết định vì chuẩn của C cố định theo sketch.

**gᵀCg = (gᵀμ)² + Var_b(gᵀxᵢ)**

Thành phần sau có thể nâng một photo có phản ứng trái dấu giữa các patch. Chưa chứng minh đây là nguyên nhân duy nhất. Đẳng thức trên áp dụng trước căn theo phần tử. Với căn có dấu rồi chuẩn hóa R, đối chứng hạng một R(μμᵀ) bằng R(μ)R(μ)ᵀ. Giữ riêng từng phép biến đổi để đo tác động của phương sai.

| Bước thêm phương sai | Δ mAP | Δ ghép theo điểm, điểm % | Δ ghép theo hạng, điểm % |
|---|---:|---:|---:|
| Không căn | +1,647 [0,722, 2,639] | −0,721 [−0,953, −0,510] | −0,468 [−0,824, −0,149] |
| Có căn | +1,437 [0,539, 2,374] | −0,623 [−0,885, −0,383] | −0,582 [−0,968, −0,225] |

20/25 lớp giảm ghép theo điểm ở cả hai đối chứng. Kiểm tra hậu nghiệm chỉ xét từng sketch chọn đúng nguồn trong hai photo cũng giảm, lần lượt 0,467 và 0,608 điểm phần trăm. Hai đường cùng giảm ở 19/25 lớp. Các so sánh bổ sung này chưa hiệu chỉnh đa kiểm định.

## Kiểm soát thang đo

Sau căn, chỉ riêng bình phương làm tỷ lệ ghép theo điểm giảm 1,371 điểm phần trăm. Tỷ lệ từng sketch chọn nguồn thay đổi −0,020 [−0,046, +0,00002] và mAP thay đổi −0,008. Phép bình phương không bảo toàn dấu của tổng hai biên. Không thể gán cả mức giảm 2,078 điểm ghép giữa F và moment cho thay đổi thông tin ảnh. Ngược lại, ở bước thêm phương sai sau căn, tỷ lệ cả hai bản vẽ cùng chọn đúng nguồn giảm 1,294 [0,727, 1,900] điểm phần trăm. Đây là thay đổi ở quyết định xếp hạng. Hai đường đi cùng một bộ dữ liệu, chưa kiểm chứng độ tổng quát.

Lượt đầu bị hết bộ nhớ khi sao chép thứ hạng. Lượt sau chỉ đổi dấu phần hạng đang so sánh. Kiểm tra độc lập với [lượt ghép cặp](mass_pairs.md) và [lượt chấm moment](mass.md) khớp ở cả F và moment. Không thay gallery hay điểm.

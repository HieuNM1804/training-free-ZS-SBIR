# Vùng gần tâm và các vị trí có cùng bán kính đóng vai trò khác nhau

[Đối chiếu bản đồ vùng ảnh](../paired-patch-support/README.md) cho thấy khi thay query ở photo, mức khớp với vùng chi tiết của sketch có thể tăng nhiều hơn ở photo khác cùng lớp so với ở ảnh nguồn. Để kiểm tra nguyên nhân, chia 49 vị trí theo 10 bình phương khoảng cách tới tâm của lưới 7 × 7. [Thiên lệch quanh tâm](../radial-structure-bias/README.md) đã được đo ở quan hệ cặp vị trí. Lần này trực tiếp thay trọng số attention ở từng head trước khi gom value.

## Thay hai thành phần độc lập

Với mỗi ảnh và head, chuẩn hóa trên 49 patch. Viết trọng số ở i thuộc nhóm r thành aᵢ = mᵣ p(i|r), với mᵣ bằng tổng trọng số trong nhóm. Đổi mᵣ theo query mới, giữ nguyên tỷ lệ p trong mỗi nhóm của query gốc, hoặc làm ngược lại. Không thay key, value hay vị trí. So sánh với hoán vị cố định của chỉ số nhóm giữ nguyên kích thước nhóm, seed 42.

| Thành phần dùng query cố định | mAP ảnh–ảnh Ext-1 / Ext-2 | mAP kết hợp Ext-1 / Ext-2 | Chênh lệch khớp vùng nguồn với ảnh cùng lớp |
|---|---:|---:|---:|
| Không thay | 66,835 / 66,080 | 76,662 / 75,984 | 0,1215 / 0,1183 |
| Chỉ tổng theo bán kính | 69,150 / 68,602 | 77,006 / 76,291 | 0,1049 / 0,1066 |
| Chỉ tỷ lệ trong từng bán kính | 68,225 / 66,575 | 76,814 / 76,053 | 0,1319 / 0,1308 |
| Thay cả hai | 69,718 / 68,455 | 77,124 / 76,354 | 0,1153 / 0,1182 |
| Chỉ tổng theo nhóm tráo | 68,546 / 67,252 | 76,915 / 76,135 | 0,1207 / 0,1181 |
| Chỉ tỷ lệ trong nhóm tráo | 69,100 / 67,941 | 76,936 / 76,236 | 0,1153 / 0,1184 |

Cột cuối tính trên bản đồ trung bình xác suất sau softmax theo head của photo, đối chiếu bản đồ tương phản pixel của sketch. Đây là phép kiểm tra vị trí độc lập với điểm cosine giữa các thông điệp value dùng để chấm mAP. Không suy ra hiệu ứng lên hạng ảnh mẫu của mô hình đầy đủ từ cột này.

## Phần nào giúp phân biệt lớp và phần nào giúp khớp đúng vùng?

Lấy trung bình khi thay một thành phần trước và sau thành phần kia. Cả hai phía và mốc đều nhận cùng một quy tắc trong mỗi hàng.

| Đóng góp | Tổng theo bán kính Ext-1 / Ext-2 | Tỷ lệ trong từng bán kính Ext-1 / Ext-2 |
|---|---:|---:|
| mAP ảnh–ảnh | +1,905 / +2,201 | +0,979 / +0,174 |
| mAP kết hợp | +0,327 / +0,304 | +0,135 / +0,066 |
| Khớp vùng của ảnh nguồn | +0,0651 / +0,0797 | −0,0145 / −0,0107 |
| Khớp vùng của photo khác cùng lớp | +0,0817 / +0,0919 | −0,0249 / −0,0228 |
| Chênh lệch | −0,0166 / −0,0122 | +0,0104 / +0,0121 |

Phần đóng góp vào mAP ảnh–ảnh do thay tổng theo bán kính vượt đối chứng tráo nhóm **0,740 [0,230, 1,226] / 1,358 [0,432, 2,579]** điểm. So với giữ nguyên cách chia tổng, thay đổi này có thể làm nhiều photo cùng giống bố cục chung của sketch. Khoảng 95% cho thay đổi chênh lệch khớp nguồn là [−0,0231, −0,0099] / [−0,0208, −0,0042]. Phần trong từng bán kính có chiều ngược lại với khoảng [0,0047, 0,0164] / [0,0073, 0,0177]. Cần phân biệt một ưu tiên vị trí cố định cho mọi ảnh với thay đổi mᵣ riêng theo từng ảnh.

[Can thiệp](../../../tf_sbir/static_spatial_bias.py) · [Mã chấm](../../../experiments/static_spatial_bias/study.py) · [Ext-1](results/position-sketchy_1.json) · [Ext-2](results/position-sketchy_2.json). T4 Kaggle, seed 42, CLIP ViT-B/32 đóng băng. Pilot 800 / 672 sketch và đủ 17.100 / 12.552 photo kể cả bản trùng. mAP@all / mAP@200. Khoảng 95% lấy mẫu lại 5.000 lần theo lớp. Một hoán vị làm đối chứng, chưa điều chỉnh nhiều phép so sánh. Không chọn lại phương pháp.

```powershell
python -m experiments.static_spatial_bias.verify
python -m pytest tests/test_static_spatial_bias.py -q
```

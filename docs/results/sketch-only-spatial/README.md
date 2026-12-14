# Khi chỉ thay cách đọc sketch, phần ưu tiên vùng tâm có giải thích lợi ích ở hình vẽ gọn không?

Trong [phép đo các bản vẽ của cùng một ảnh](../sketch-centering/README.md), hình vẽ gọn có xu hướng được lợi hơn khi thay query. Nhưng lần đó cả sketch, photo và mốc đều đổi. Lần này chỉ thay cách đọc thị giác của sketch. Giữ nguyên descriptor của mỗi photo, phép chuẩn hóa từ 4.096 mốc seen, B1 và bằng chứng từ cục bộ của [bản khóa](../static-patch-read/README.md). Tất cả điều kiện cùng chia softmax trên 49 patch.

Với mỗi head, gọi a và b là logit gốc và logit dùng query cố định. Từ các mốc đã duyệt, tính trung bình log tỷ số khối lượng attention mới trên cũ tại 10 bán kính, trải về 49 vị trí rồi trừ trung bình không gian như [thử nghiệm ưu tiên bán kính](../spatial-prior-test/README.md). Gọi bản đồ chung này là h. Bốn hàng dưới lần lượt dùng a, a+h, b−h, b cho sketch. Phần dư bao gồm mọi sai khác so với h, kể cả các thay đổi ưu tiên vị trí phụ thuộc ảnh.

| Logit sketch | mAP ảnh–ảnh Ext-1 / Ext-2 | Trúng ảnh mẫu top 10 | mAP kết hợp Ext-1 / Ext-2 | Trúng ảnh mẫu top 10 |
|---|---:|---:|---:|---:|
| a | 67,548 / 65,601 | 539 / 464 | 76,694 / 75,289 | 436 / 493 |
| a+h | 68,624 / 67,054 | 557 / 508 | 76,880 / 75,411 | 436 / 504 |
| b−h | 68,499 / 66,872 | 506 / 450 | 76,777 / 75,367 | 414 / 478 |
| b | 69,389 / 68,045 | 507 / 497 | 76,964 / 75,498 | 417 / 494 |

Tính đóng góp từng phần bằng trung bình chênh lệch theo hai thứ tự thêm vào. Với mỗi sketch, lấy độ trải và độ lệch tâm của nét vẽ đã đo độc lập từ tương phản đầu vào. Trừ trung bình mỗi ảnh nguồn trước khi hồi quy, kiểm soát độ lệch tâm và ước lượng lại khi lấy mẫu lớp. Đơn vị độ dốc là điểm AP cho mỗi đơn vị patch của độ trải.

| Thành phần thị giác | ΔmAP Ext-1 / Ext-2 | Độ dốc Ext-1, khoảng 95% | Độ dốc Ext-2, khoảng 95% |
|---|---:|---:|---:|
| Ưu tiên bán kính chung | +0,983 / +1,313 | −0,002 [−0,439, 0,366] | −0,327 [−0,875, 0,195] |
| Phần dư | +0,859 / +1,131 | −0,792 [−1,201, −0,419] | −1,166 [−1,586, −0,761] |
| Toàn bộ | +1,841 / +2,444 | −0,794 [−1,427, −0,312] | −1,493 [−2,374, −0,636] |

Giả thuyết ban đầu dự báo độ dốc âm nằm ở h. Dữ liệu cho thấy h giúp tăng mAP trung bình nhưng chỉ phần dư có độ dốc âm rõ trên cả hai split. Đây là liên hệ giữa những bản vẽ có sẵn. Mức chi tiết và phong cách vẽ có thể cùng thay đổi với độ trải. Không dịch, phóng to hay tạo thêm ảnh để đo.

Ở bản kết hợp, thay toàn bộ query sketch tăng 0,270 [0,081, 0,497] / 0,210 [−0,080, 0,530] điểm. Các khoảng cho độ dốc theo độ trải đều chứa 0. Cả hai split có nhiều lượt tìm đúng ảnh mẫu hơn ở a+h so với b. Vì vậy mAP theo lớp và truy hồi đúng vật thể cần báo cáo riêng.

[Thiết kế và chấm](../../../experiments/sketch_only_spatial/study.py) · [Ext-1](results/side-sketchy_1.json) · [Ext-2](results/side-sketchy_2.json). Kaggle T4, 14.179 / 12.694 sketch, 17.100 / 12.552 photo kể cả các dòng trùng, mAP@all / mAP@200. Seed 42, 5.000 lần lấy mẫu lại theo lớp, chưa hiệu chỉnh nhiều phép thử. Không thay đổi cấu hình đã khóa hoặc chấm lại TU.

```powershell
python -m experiments.sketch_only_spatial.verify
```

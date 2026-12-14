# Khớp vùng nét vẽ và nhận ra đúng ảnh mẫu là hai phép thử khác nhau

Một giả thuyết về [đầu đọc cố định](../static-patch-read/README.md) là CLIP chọn trên photo đúng những vùng được vẽ trong sketch. So với nền của chính ảnh mẫu, một vùng có thể rất nổi bật. Tuy nhiên vùng đó còn có thể xuất hiện ở nhiều ảnh khác cùng lớp. Cần so khớp với cả những ứng viên này.

## Đo bằng 49 số

Trên ảnh gốc, chia theo 7 × 7 patch của CLIP. Đại lượng chi tiết là căn bậc hai trung bình phương sai trong patch của ba kênh đầu vào. Nó đo tương phản cục bộ, chưa có mặt nạ nét vẽ hay vùng vật thể. Bản đồ logit là trung bình theo 12 head trước softmax khi dùng query gốc hoặc query cố định. Đối chứng sau softmax lấy trung bình 12 phân bố trên 49 patch.

Trừ trung bình vị trí rồi chuẩn hóa mỗi bản đồ và tính tích vô hướng giữa hai ảnh. Với bản đồ hằng, vector sau chuẩn hóa bằng 0. Với bản đồ có phương sai dương, đây là tương quan Pearson. Tính điểm trước, sau đó dùng ID ảnh mẫu để đo chênh lệch giữa ảnh nguồn và các photo khác cùng lớp. Không đưa bản đồ hay điểm này vào phương pháp đã khóa.

| So sánh trên toàn bộ Sketchy | Khớp nguồn Ext-1 / Ext-2 | Khớp photo khác cùng lớp | Chênh lệch | Trúng nguồn top 10 |
|---|---:|---:|---:|---:|
| Chi tiết sketch với logit photo gốc | 0,360 / 0,322 | 0,228 / 0,207 | 0,132 / 0,115 | 281 / 313 |
| Chi tiết sketch với logit photo cố định | 0,408 / 0,388 | 0,299 / 0,288 | 0,110 / 0,100 | 306 / 334 |
| Logit gốc ở cả hai ảnh | 0,303 / 0,310 | 0,170 / 0,173 | 0,132 / 0,137 | 277 / 293 |
| Logit cố định ở cả hai ảnh | 0,361 / 0,356 | 0,213 / 0,207 | 0,148 / 0,149 | 361 / 399 |
| Logit sketch gốc, photo cố định | 0,274 / 0,279 | 0,123 / 0,122 | 0,150 / 0,157 | 285 / 304 |
| Logit sketch cố định, photo gốc | 0,365 / 0,357 | 0,224 / 0,219 | 0,140 / 0,138 | 344 / 339 |
| Chi tiết ở cả hai ảnh | 0,272 / 0,275 | 0,145 / 0,146 | 0,127 / 0,129 | 363 / 403 |

**Khi dùng chi tiết trên sketch**, thay query của photo tăng khớp nguồn 0,048 / 0,066 nhưng tăng khớp photo khác cùng lớp 0,070 / 0,081. Chênh lệch giảm 0,022 [−0,033, −0,011] / 0,015 [−0,028, −0,003]. Thay đổi của chính chênh lệch khi lấy trung bình xác suất sau softmax là −0,0035 / +0,0038, hai khoảng đều chứa 0. Không thể dùng độ khớp tuyệt đối để quy lợi ích của đầu đọc cho khả năng tìm ra nét vẽ.

**Khi dùng logit trên cả hai ảnh**, chênh lệch lại tăng 0,016 [0,007, 0,024] / 0,012 [0,003, 0,021]. Xác suất thắng một photo khác cùng lớp tăng 2,14 / 1,49 điểm phần trăm. Tỷ lệ tìm đúng ảnh mẫu trong top 10 toàn gallery tăng 0,592 [0,248, 0,948] / 0,835 [0,405, 1,294] điểm phần trăm. Với đối chứng lấy trung bình trọng số sau softmax, số trúng chỉ chuyển từ 209 / 310 sang 223 / 300. Việc áp dụng cùng phép đọc trên hai miền thay đổi cách đo sự tương ứng. Một bản đồ chi tiết đơn giản trên cả hai ảnh vẫn có số trúng tương đương bản đồ logit cố định.

**Liên hệ với đầu vào.** Trong một sketch, tương quan không gian trung bình giữa chi tiết với hệ số của ln_pre là −0,985 / −0,985. Tương quan giữa chi tiết với logit chuyển từ 0,528 / 0,527 lên 0,683 / 0,678. Ở photo chuyển từ 0,266 / 0,258 lên 0,299 / 0,306. Bản đồ cuối có liên hệ với tương phản cục bộ của chính sketch mạnh hơn ở photo.

[Ext-1](results/support-sketchy_1.json) · [Ext-2](results/support-sketchy_2.json) · [Tính bản đồ](../../../tf_sbir/paired_patch_support.py) · [Chấm](../../../experiments/paired_patch_support/study.py). ViT-B/32 đóng băng, seed 42, hai T4 Kaggle, toàn bộ 14.179 / 12.694 sketch và 17.100 / 12.552 photo kể cả các dòng trùng. Hạng trung bình khi hòa. Các khoảng 95% lấy mẫu lại theo lớp 5.000 lần, chưa hiệu chỉnh nhiều so sánh. Đánh giá hậu kiểm, không chọn lại phương pháp.

```powershell
python -m experiments.paired_patch_support.verify
python -m pytest tests/test_paired_patch_support.py -q
```

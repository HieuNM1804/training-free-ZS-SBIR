# B1 và 49 patch không cần bộ mốc photo seen

Dùng nguyên B1 k = 601, β = 30, cosine trực tiếp giữa [các thông điệp patch với query cố định](../static-patch-read/README.md), và trùng từ W. Điểm = W × (B1 + V)/2. Mô hình nhận checkpoint, constants.pt và raw-text-bank.pt của từ điển có sẵn. Không nhận anchors.pt, không dùng phản hồi từ gallery, không chuẩn hóa bằng photo seen, không dùng ma trận hiệp phương sai.

Đây là phép thử từ pixel của [hàng 1000](../static-score-attribution/README.md) trên toàn bộ Sketchy. Giữ hai cosine cố định. Ba chữ số theo thứ tự sau chỉ ảnh hưởng tới W.

- Chữ số thứ nhất bật phản chiếu trong MLP cuối cho cả hai miền khi tính từ.
- Chữ số thứ hai chuyển từ một phân bố CLS sang tổng có trọng số của căn bậc hai xác suất tại từng patch của sketch. Khi bỏ prior, bình phương kết quả trước chuẩn hóa.
- Chữ số thứ ba lấy trung bình hình học với prior B1 của sketch ở β = 10 như cấu hình cũ. Không thay β của B1 chính.

| Cấu hình | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 | Trượt hoàn toàn | Trúng ảnh mẫu top 10 |
|---|---:|---:|---:|---:|
| B1 | 68,460 / 73,863 | 69,887 / 67,546 | 1.075 / 691 | 385 / 380 |
| 000 | 76,069 / 77,319 | 72,426 / 71,013 | 1.270 / 858 | 379 / 464 |
| 001 | 76,078 / 78,306 | 73,423 / 71,758 | 1.273 / 846 | 405 / 487 |
| 010 | 76,370 / 77,605 | 73,301 / 71,917 | 1.211 / 783 | 359 / 436 |
| 011 | 76,506 / 78,781 | 74,284 / 72,556 | 1.217 / 791 | 384 / 478 |
| 100 | 76,370 / 77,837 | 72,679 / 71,379 | 1.273 / 880 | 393 / 484 |
| 101 | 76,313 / 78,864 | 73,690 / 72,244 | 1.261 / 860 | 414 / 493 |
| 110 | 76,673 / 78,245 | 73,435 / 72,067 | 1.217 / 788 | 369 / 429 |
| 111 | **76,755 / 79,388** | **74,479 / 72,909** | 1.215 / 802 | 408 / 473 |

Trung bình hai split của hàng 111 là 75,617. So với B1 mạnh, chênh lệch +8,295 [5,890, 10,696] / +4,592 [1,244, 7,778]. Hàng 111 được xác định trước, cần vượt 75 và hơn B1 ít nhất 5 điểm trên **từng** split để chuyển giao. Ext-2 không đạt cả hai điều kiện, nên không chạy phương pháp này trên TU.

| Đóng góp trung bình qua sáu thứ tự, mAP | Ext-1 | Ext-2 |
|---|---:|---:|
| Phản chiếu | +0,273 [−0,145, 0,737] | +0,216 [−0,494, 1,102] |
| Đọc cục bộ | +0,370 [−0,212, 1,041] | +0,824 [−0,535, 2,156] |
| Prior B1 | +0,044 [−0,299, 0,382] | +1,012 [0,407, 1,554] |

Ở Ext-2, prior tăng mAP nhưng tỷ lệ có ít nhất một ảnh đúng lớp chỉ tăng 0,011 điểm phần trăm trung bình qua các thứ tự. Đọc cục bộ cải thiện tỷ lệ này 0,542 điểm phần trăm, khoảng 95% vẫn chứa 0. Mức tăng trên pilot không giữ nguyên khi chấm đủ. Trên cùng chỉ số truy vấn pilot, độ lệch AP lớn nhất với phép phân rã trước dưới 0,000102 trên thang 0–1.

**Kiểm tra tính độc lập.** Mã lần đầu tại fc3180c tính trực tiếp softmax sau phản chiếu trên photo. Ext-1 dừng vì hai xác suất trong 601 từ lệch tối đa 0,0000011623 giữa hai lần lặp một ảnh trong batch, vượt ngưỡng 0,000001. [Ext-2 của lần đầu](results/local-sketchy_2.json) đã chạy xong. Ở 2886f44 dùng đúng cách của bản khóa, cộng độ thay đổi logit vào log xác suất gốc rồi softmax. Giữ ngưỡng kiểm tra cũ, chạy lại cả hai split từ pixel. Trên Ext-2 của hàng 111, chênh lệch AP lớn nhất giữa hai cách là 0,000175 và precision trùng toàn bộ. Kết quả chính dùng lần chạy lại. Sai số do chấm theo batch và cách tách CLIP có thể đổi một ảnh tại ngưỡng so với dữ liệu cache.

[Mã độc lập](../../../tf_sbir/local_without_anchors.py) · [Mã chấm](../../../experiments/local_without_anchors/study.py) · [Ext-1](results/aligned-sketchy_1.json) · [Ext-2](results/aligned-sketchy_2.json). CLIP ViT-B/32 đóng băng, hai T4 Kaggle, seed 42, 14.179 / 12.694 sketch, đủ 17.100 / 12.552 photo, không bỏ bản trùng. Khoảng 95% lấy mẫu lại theo lớp 5.000 lần. Chấm theo batch và đối chiếu bộ chấm từng truy vấn ở mỗi 4.096 dòng.

```python
from tf_sbir.local_without_anchors import LocalWithoutAnchors

model = LocalWithoutAnchors(checkpoint)
scores = model.scores(model.encode([sketch], "sketch"), model.encode(photos, "photo"))
```

```powershell
python -m experiments.local_without_anchors.verify
python -m pytest tests/test_local_without_anchors.py -q
```

# Trùng tên hai lần có đáng tin hơn?

[Giữ ảnh nguồn và thay sketch](../endpoint-rotation-average/donors.md) cho thấy phân bố tên sau khi biết hai ảnh đồng ý thường tập trung hơn ở cặp thật. Nhưng ở chiều SBIR, sketch được giữ cố định và photo thay đổi. Kiểm tra lần lượt việc đổi chiều, ảnh hưởng của mức trùng từ ban đầu và can thiệp vào điểm truy hồi.

## Xác suất có điều kiện

p và y là hai phân bố tên trên 601 từ từ đầu đọc cục bộ sketch và đầu đọc photo của [hệ thống bộ lọc cố định](../static-patch-read/README.md). G gồm nhánh hình học text, nhánh thị giác và hệ số hiệp phương sai. G có thể âm.

```text
W = Σ pᵢ yᵢ          rᵢ = pᵢ yᵢ / W
C = Σ rᵢ²             Cᵧ = Σ yᵢ²
S = G W C             S′ = G W (1 − C)
```

W là xác suất trùng tên của hai lần rút độc lập theo p và y. r là phân bố tên khi **đã biết** hai lần rút trùng nhau. C là xác suất rút hai lần theo r được cùng tên, tương đương hàm mũ của âm entropy Rényi bậc hai. W C là xác suất cặp đầu trùng tên và một lần rút mới từ r lặp lại tên vừa trùng. Nếu yêu cầu hai cặp độc lập từ p và y đều đồng ý cùng một tên thì kết quả sẽ là W² C.

Dùng xác suất tập trung để đo độ tin cậy có tiền lệ. [Ming và cộng sự, NeurIPS 2022](https://papers.neurips.cc/paper_files/paper/2022/hash/e43a33994a28f746dcfd53eb51ed3c2d-Abstract-Conference.html) dùng mức khớp khái niệm cao nhất để nhận ra ảnh ngoài phân bố. C không phải xác suất hai ảnh cùng lớp đã hiệu chuẩn. Đây là giả thuyết về việc hai ảnh có cùng một giả thuyết tên nổi trội sau khi khớp. Trên gallery tính chính xác bằng một tích ma trận cho W và một tích giữa các xác suất bình phương cho tử số của C.

## Dữ liệu đầy đủ và đảo chiều

Dùng 14.179 / 12.694 sketch, 17.100 / 12.552 photo, gồm cả ảnh trùng. Ext-1 dùng mAP@all, Ext-2 dùng mAP@200. Một điểm cao hơn cho nguồn so với một photo khác lớp được tính một lần thắng. Hòa được nửa điểm. Hàng C/Cᵧ dùng biến đổi tăng nghiêm ngặt x/(1+x) trước khi chấm để điểm trong khoảng cho phép của evaluator.

| Điểm | mAP | Thắng photo khác lớp (%) | Thắng 99 nguồn cùng lớp (%) | Trúng nguồn top 10 | Trượt lớp |
|---|---:|---:|---:|---:|---:|
| W | 74,663 / 73,972 | 96,023 / 95,620 | 53,895 / 54,251 | 171 / 293 | 1.378 / 1.045 |
| C | 21,718 / 27,996 | 71,107 / 68,361 | 50,426 / 49,869 | 48 / 63 | 5.406 / 3.435 |
| Cᵧ | 5,499 / 9,566 | 51,249 / 49,512 | 50,092 / 49,917 | 19 / 5 | 10.273 / 5.437 |
| C/Cᵧ | 15,217 / 24,312 | 80,960 / 81,227 | 49,601 / 49,302 | 12 / 18 | 1.220 / 735 |
| G | 71,981 / 71,437 | 96,513 / 95,017 | 60,548 / 62,109 | 585 / 528 | 702 / 275 |
| WG | 76,964 / 75,498 | 97,026 / 95,978 | 58,474 / 59,591 | 417 / 494 | 1.166 / 710 |
| WG C | 73,128 / 75,162 | 95,324 / 94,908 | 56,608 / 57,613 | 366 / 411 | 1.294 / 819 |
| WG (1 − C) | 63,568 / 66,478 | 94,636 / 91,797 | 55,776 / 57,037 | 356 / 403 | 768 / 416 |
| WG Cᵧ | 70,521 / 74,602 | 94,332 / 94,276 | 55,993 / 57,009 | 337 / 387 | 1.489 / 1.020 |

**Dự đoán 1 đúng về chiều.** Với C, khi giữ photo, cặp thật thắng 88,915% / 87,667% trước sketch khác lớp. Khi giữ sketch, tỷ lệ giảm 17,808 [11,796, 24,255] / 19,305 [12,173, 26,762] điểm phần trăm. Với W mức giảm là 1,085 / 0,847. Hai nhóm đối thủ có thành phần khác nhau. [Đối chiếu cùng tập nguồn](reciprocal.md) kiểm tra lại với cùng trọng số.

## Tại cùng mức trùng từ W

Trong từng truy vấn, đối với mỗi photo đúng lớp, tìm hai photo sai lớp có log W chặn hai phía gần nhất. Loại khỏi thống kê phụ các trường hợp không có đủ hai phía. Không loại bất cứ hàng nào khỏi bảng xếp hạng. Nội suy tuyến tính giá trị đối chứng tại log W của photo đúng. Đầu thấp có W nhỏ hơn, đầu cao có W lớn hơn hoặc bằng. Nếu hòa ở đầu cao, dùng giá trị đầu tiên theo thứ tự gốc. Sau đó lấy trung bình các chênh lệch trong mỗi truy vấn, cho mỗi truy vấn có đối chứng cùng trọng số. Có thể dùng lại cùng một photo sai nhiều lần.

Mức bao phủ trung bình 58,68% / 73,72% số photo đúng. Mọi truy vấn đều có ít nhất một so sánh. Độ rộng trung bình giữa hai đầu trên thang log W là 0,136 / 0,079. Kết quả không suy rộng cho các photo đứng hẳn trên mọi đối thủ sai lớp.

| Photo đúng trừ giá trị nội suy | Ext-1 | Ext-2 |
|---|---:|---:|
| log C | −0,108 [−0,256, 0,013] | −0,039 [−0,170, 0,076] |
| log Cᵧ | −0,037 [−0,257, 0,143] | +0,092 [−0,105, 0,266] |
| log(C/Cᵧ) | −0,072 [−0,186, 0,059] | −0,131 [−0,228, −0,037] |
| G | +0,046 [0,031, 0,062] | +0,029 [0,015, 0,044] |

**Dự đoán 2 không đạt.** Khi giữ gần bằng W, độ tập trung theo tên trùng không còn ưu thế theo dự đoán. Khi xét riêng những photo đúng có sketch nguồn, chênh lệch log(C/Cᵧ) là −0,113 [−0,227, −0,003] / −0,123 [−0,225, −0,033]. Trong nhóm photo mở rộng là −0,063 [−0,182, 0,072] / −0,131 [−0,228, −0,034]. Chỉ phân nhóm photo đúng. Đối thủ sai vẫn gồm toàn bộ photo sai lớp. G có dấu dương ngay ở nhóm có và không có sketch nguồn. Nội suy không loại được mọi khác biệt về lớp hoặc phân bố điểm, nên không diễn giải là kết quả nhân quả.

**Dự đoán 3 không đạt.** WG C kém WG 3,836 [1,010, 7,613] / 0,337 [−1,171, 2,131] điểm mAP, tăng tổng 237 lượt trượt. Bỏ phần này và chỉ dùng WG(1−C) giảm số lượt trượt nhưng còn làm mAP thấp hơn nữa. C/Cᵧ tăng mạnh tỷ lệ thắng đối thủ khác lớp so với C mà mAP lại giảm. [Giữ phần xác suất ổn định sau khi trùng từ](retained.md) là phép kiểm tra tiếp theo.

## Kiểm chứng

Chạy `a00403d5` dừng do gọi sai mô-đun so sánh hạng, chưa ghi kết quả. Chỉ sửa đường dẫn hàm ở `de6cecf0`. Hai GPU T4, tái sử dụng chỉ mục gốc. Đối chiếu điểm WG và G với lượt chấm trước. Khoảng 95% lấy mẫu lại theo lớp, thăm dò sau nhiều phép thử. Không dùng TU cho nhánh này. Mã chạy trên Kaggle cần chỉ mục `/kaggle/working/spatial-evidence-crossover/encoded` từ [lượt mã hóa chung](../spatial-evidence-crossover/README.md).

[Mã chấm](../../../experiments/conditional_noun_concentration/study.py) · [Phép đối chiếu](../../../tf_sbir/conditional_noun_concentration.py) · [Ext-1](results/collision-sketchy_1.json) · [Ext-2](results/collision-sketchy_2.json)

```text
python -m pytest tests/test_conditional_noun_concentration.py -q
python -m experiments.conditional_noun_concentration.verify
```

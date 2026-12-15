# Vị trí có giúp kiểm chứng từng từ trùng giữa hai ảnh?

[Đổi cặp từ giữa hai photo](../sketched-word-switch/spatial.md) cho thấy ba bản đồ chung của một ảnh giữ phần lớn lợi thế khớp vị trí liên quan đến cặp từ đó. Ở đây thử đưa kết quả vào điểm truy hồi. Không thể dùng ánh xạ thật giữa sketch và photo để chọn từ đích, nên mọi từ được xét với đúng trọng số của nó trong W.

## Biểu diễn từng photo

Dùng [phân rã của CLIP gốc](../sketched-word-switch/plane.md) và dựng X = E(I − P). E chứa 49 đóng góp patch sau khi trừ phần phân bổ theo độ lớn, P là phép chiếu lên hai vector CLS trước và sau thông điệp patch cuối. Với mỗi photo, lấy một cơ sở trực chuẩn B trên 49 vị trí từ ba bản đồ đã trừ trung bình, gồm tỷ lệ độ lớn của từng đóng góp và hai hình chiếu theo hướng hiệu và tổng của hai vector CLS. B chỉ phụ thuộc vào một ảnh.

Với mỗi từ w, xét nó so với trung bình từ theo phân bố y₀ trước thông điệp cuối. Đặt c(w) = t(w) − Σᵥ y₀(v)t(v). Vì c(w) = Σᵥ≠w y₀(v)(t(w) − t(v)), sau chuẩn hóa cách tính này cùng hướng với so từ w với kỳ vọng các đối thủ còn lại. Dùng phân bố trước thông điệp vì không muốn chính từ đã được tăng xác suất quyết định đối thủ của nó. Đây là một giả định.

```text
b(w) = normalize(Bᵀ X c(w))
m(w) = B b(w)
s · m(w) = (sᵀ B) b(w)
```

s là 49 độ tương phản sketch đã trừ trung bình và chuẩn hóa L2. Thay vì lưu 49 số cho từng từ, nhánh chính chỉ cần 49 × 3 số cho B và 3 × 601 hệ số. Tổng cộng 1.950 so với 29.449 số cho phần bản đồ. Vẫn cần toàn bộ CLIP để tính chúng. Lần chạy ablation còn giữ cả bản đồ đầy đủ để so sánh.

## Từ điểm trùng từ sang hai sự kiện đồng thời

[Charikar, STOC 2002, mục 3](https://courses.compute.dtu.dk/02289/2022/approxds/charikar.pdf) cho xác suất hai vector nằm cùng phía của siêu phẳng ngẫu nhiên đi qua gốc. Dùng công thức chính xác. Không rút số ngẫu nhiên trong bước chấm.

```text
C(s,m) = 1 − arccos(s · m) / π
S = G Σw p(w) y(w) 2 C(s,m(w))
```

Hai ảnh lần lượt rút tên độc lập theo p và y. Khi hai tên giống nhau, kiểm tra thêm hai bản đồ có cùng dấu theo một hướng ngẫu nhiên hay không. Hệ số 2 lấy mức hai dấu độc lập làm mốc. Nếu thiếu thông tin vị trí, dùng C = 1/2. Đây là phép tính theo góc của hai vector đã chuẩn hóa. Không giả định C là xác suất đúng lớp được hiệu chuẩn. Thừa số G giữ nguyên kể cả khi âm.

Ý tưởng phân bổ theo vị trí có tiền lệ trong [phân rã CLIP theo hướng text](https://arxiv.org/html/2310.05916v4). Phần cần chứng minh riêng là dùng không gian ba bản đồ, có kiểm soát hai quyết định toàn ảnh, để gắn **đúng hỗ trợ vị trí của từ đó** vào từng hạng của W. Đây là can thiệp vào WG sẵn có, các thành phần của WG tiếp tục có các nguồn và giới hạn riêng trong [báo cáo gốc](../static-patch-read/README.md). Chưa xem phương án trên WG là phương pháp chính mới.

## Pilot với đầy đủ gallery

Giữ protocol trước, 32 sketch mỗi lớp, 800 / 672 sketch. Mọi lượt dùng đủ 17.100 / 12.552 photo. Mỗi ô ghi Ext-1 / Ext-2. Thắng trong lớp dùng hạng trung bình khi hòa. Trúng nguồn đếm ở top 10 toàn gallery. Trượt đo theo lớp ở top 100 / 200. Chỉ hai dòng đầu của bảng sau dùng trực tiếp B1 mạnh hoặc nhân W gốc. Bốn dòng tiếp theo cũng dùng CLS gốc cho phân bố từ. Bảng sau đó dùng G và W của đầu đọc cố định.

| B1 và W từ CLS | mAP | Thắng trong lớp (%) | Trúng nguồn | Trượt |
|---|---:|---:|---:|---:|
| B1 | 68,133 / 69,699 | 64,452 / 62,379 | 15 / 14 | 40 / 33 |
| B1 × W | 73,746 / 72,382 | 60,932 / 60,745 | 11 / 10 | 61 / 37 |
| Vị trí trung bình của photo | 73,689 / 72,311 | 63,893 / 64,345 | 30 / 35 | 58 / 38 |
| Ba bản đồ theo từ | 73,816 / 72,474 | 64,322 / 64,838 | 30 / 38 | 60 / 39 |
| Giữ toàn bộ X | 73,838 / 72,557 | 64,856 / 65,295 | 35 / 39 | 61 / 39 |
| Tráo bản đồ giữa các từ | 73,673 / 72,356 | 57,035 / 58,427 | 14 / 24 | 56 / 36 |

| Đầu đọc cố định | mAP | Thắng trong lớp (%) | Trúng nguồn | Trượt |
|---|---:|---:|---:|---:|
| G | 72,401 / 71,856 | 64,978 / 62,079 | 22 / 26 | 29 / 11 |
| WG | 77,124 / 76,354 | 62,418 / 60,703 | 23 / 21 | 58 / 35 |
| Vị trí trung bình của photo | 76,850 / 76,202 | 65,106 / 63,720 | 47 / 35 | 56 / 36 |
| Ba bản đồ theo từ | 76,904 / 76,219 | 65,436 / 64,116 | 48 / 40 | 57 / 35 |
| Giữ toàn bộ X | 76,995 / 76,350 | 65,901 / 64,546 | 45 / 43 | 56 / 37 |
| Chỉ độ lớn pᵢ | 76,990 / 76,122 | 65,013 / 63,644 | 44 / 39 | 55 / 31 |
| Chỉ hướng hiệu hai đầu mút | 76,985 / 76,083 | 65,539 / 63,798 | 35 / 42 | 55 / 33 |
| Tráo bản đồ giữa các từ | 76,955 / 75,960 | 58,586 / 58,444 | 25 / 24 | 54 / 28 |

**Không đạt điều kiện chạy toàn bộ.** Ở WG, kiểm tra ba bản đồ tăng số lượt đúng nguồn từ 44 lên 88 trên hai pilot. Có 32 / 25 lượt mới và mất 7 / 6 lượt cũ. Tỷ lệ thắng tăng 3,018 [2,192, 3,975] / 3,412 [2,156, 4,751] điểm phần trăm. mAP giảm 0,219 [0,056, 0,390] / 0,136 [−0,149, 0,457] điểm. Trên B1 × W gốc, mAP tăng 0,070 / 0,092 điểm với hai khoảng chứa 0.

### Lợi ích nào thực sự liên quan đến từ?

Đối chứng trung bình dùng WG nhân 2 Σw y(w) C(s,m(w)). Nó giữ ảnh, bố cục, các từ của photo và độ tin cậy của photo. Cách này bỏ sự phụ thuộc giữa từ được dùng để ghép và từ được dùng để xác minh vị trí. Khác biệt chính xác giữa ứng viên và đối chứng bằng 2G nhân hiệp phương sai dưới y của p(w) và C(s,m(w)).

So với đối chứng này, ứng viên tăng 0,330 [0,134, 0,492] / 0,395 [0,216, 0,574] điểm phần trăm tỷ lệ thắng. Đây chỉ là 10,9% / 11,6% mức tăng so với WG khi thêm theo thứ tự trung bình rồi gắn đúng từ. Tráo thứ tự 601 bản đồ bằng cùng hoán vị seed 42 làm giảm tỷ lệ thắng mạnh. Nhưng nó còn phá phân bố hỗ trợ được lấy trung bình theo y. Vì thế so với phương án tráo từ riêng lẻ sẽ phóng đại vai trò của việc gắn đúng từ.

Mặc dù ba bản đồ giữ phần lớn hiệu khớp vị trí ở thí nghiệm trước, tỷ lệ thắng vẫn thấp hơn dùng tất cả vị trí 0,465 [0,103, 0,839] / 0,430 [0,116, 0,762] điểm. Không chọn một đối chứng làm ứng viên thay thế. Phép thử [điều kiện theo dấu trùng](condition.md) tách riêng tác động chung của vị trí.

## Tái lập

Hai T4 Kaggle, CLIP ViT-B/32 đóng băng, seed 42. Giữ nguyên từ điển, prompt và mọi dòng trùng byte. B1 k = 601, β = 30. Nhánh WG dùng cùng prior β = 10, đầu đọc cố định và 4.096 mốc seen. Cả hai cùng chạy trong một tiến trình mỗi split, nhưng nhánh B1 gốc không dùng mốc để tính điểm. Các khoảng 95% từ 5.000 lần lấy mẫu lại theo lớp, chưa hiệu chỉnh nhiều phép thử.

Kiểm thử phép chiếu đầy đủ cho thấy nếu trừ trực tiếp hai đáp ứng gần bằng nhau ở float32, sai lệch sau chuẩn hóa có thể lên tới 0,044 trên dữ liệu tổng hợp. Mã dùng từ có logit lớn nhất làm gốc khi trừ kỳ vọng ở float64 rồi chuẩn hóa hướng c trước khi chiếu. Thay đổi trước khi chạy, không chỉnh dựa trên điểm benchmark.

[Thiết kế](../../../experiments/word_spatial_agreement/study.py) · [Mã tính điểm](../../../tf_sbir/word_spatial_agreement.py) · [Ext-1](results/spatial-pilot-sketchy_1.json) · [Ext-2](results/spatial-pilot-sketchy_2.json)

```powershell
python -m pytest tests/test_word_spatial_agreement.py -q
python -m experiments.word_spatial_agreement.verify
```

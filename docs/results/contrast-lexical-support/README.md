# Khi nào khác biệt giữa các vùng của sketch có ích cho truy vấn qua từ?

Trên hai mẫu thử Sketchy, dùng tương phản đầu vào để giải thích biến thiên hỗ trợ từng từ giữa các patch khôi phục 20,39% / 21,72% phần năng lượng còn thiếu của phép chiếu. mAP kết hợp giảm 0,018 / 0,070 điểm. Hai khoảng 95% đều chứa 0. **Dừng ở pilot.**

## Giả thuyết

Bản [đối chiếu từng patch](../local-lexical-agreement/README.md) ưu tiên từ có bằng chứng ổn định trên nhiều vị trí. Một từ có thể chỉ xuất hiện ở nơi có nét. [Biến thiên của hệ số chuẩn hóa đầu vào](../sketch-contrast-transport/README.md) có thể giải thích sự không đồng đều này. Nếu đúng, cho phép mỗi từ có một phân bố không gian phụ thuộc vào hệ số đó có thể cứu những từ phù hợp nhưng bị phạt quá nặng.

Với từng sketch, aᵢ là trọng số của vị trí i lấy từ độ lớn đóng góp vào CLS cuối, tổng bằng 1. pᵢw là xác suất từ w tại vị trí i từ [phép đọc cũ](../../../tf_sbir/local_agreement_retrieval.py). Đặt z bằng nghịch đảo mẫu số ln_pre chuẩn hóa theo a, có trung bình 0 và phương sai 1. Nếu trường hằng, dùng z = 0. Mỗi từ có hai hệ số b = Eₐ√p và d = Eₐ(z√p). Ta tính tích vô hướng lớn nhất với một hàm không âm, chuẩn đơn vị trong không gian có trọng số a.

```text
h(t) = (b + t d) / √(1 + t²)
t*   = clip(d/b, −1/max z, −1/min z)
```

Khoảng cắt bảo đảm 1 + tzᵢ ≥ 0 trên các vị trí có trọng số dương. Công thức suy ra từ đạo hàm của h hoặc chiếu lên hai trục trực chuẩn 1 và z. Trường hằng hay p bằng 0 trên mọi vị trí trả về b. Chỉ thay b bằng h(t*) cho từng từ, giữ hệ số từ B1 và độ dịch logit, chuẩn hóa lại trên 601 từ. Photo, 4.096 mốc seen, bộ lọc thị giác, k, β và hàm tính điểm cố định. Tính độc lập trên từng sketch, không học tham số.

[Probability Product Kernels, mục 2.1](https://people.cs.uchicago.edu/~risi/papers/KondorJebaraICML03.pdf) và [RootSIFT, mục 3](https://www.robots.ox.ac.uk/~vgg/publications/2012/Arandjelovic12/arandjelovic12.pdf) đã sử dụng hình học căn xác suất. [TraceCLIP](https://arxiv.org/abs/2607.26107) nghiên cứu đóng góp của patch. Giả thuyết riêng ở đây là cho phép từng từ thay đổi theo một họ hàm affine không âm của hệ số chuẩn hóa ngay trên sketch.

## Đối chứng

| Cách tính hỗ trợ từ | Ext-1 mAP@all | Ext-2 mAP@200 | Tỉ lệ năng lượng khôi phục (%) | Truy vấn có P bằng 0 |
|---|---:|---:|---:|---:|
| b như cũ | 77,124 | 76,355 | 0 / 0 | 58 / 35 |
| h(t*) | 77,106 | 76,285 | 20,39 / 21,72 | 58 / 34 |
| Cho phép hàm có dấu, √(b²+d²) | 77,106 | 76,284 | 20,49 / 21,81 | 58 / 34 |
| Mọi hàm không âm chuẩn 1, √Eₐp | 76,845 | 76,460 | 100 / 100 | 57 / 32 |
| Hoán vị vị trí trước chuẩn hóa z | 76,989 | 76,291 | 6,60 / 6,63 | 59 / 34 |
| Thay trường đầu vào bằng PC1 của patch trước attention cuối | 77,154 | 76,307 | 26,82 / 27,82 | 58 / 35 |

Năng lượng là tổng bình phương hỗ trợ trên 601 từ trước hệ số từ B1. Cauchy–Schwarz cho b ≤ h(t*) ≤ √(b²+d²) ≤ √Eₐp. Cận cuối có năng lượng 1. Tỉ lệ là tổng năng lượng tăng thêm chia cho tổng 1 − ∑w b² trên mọi truy vấn. Nó mô tả khả năng khớp một phân bố không gian, chưa đo khả năng phân biệt photo. Việc PC1 thu hồi nhiều hơn nhưng vẫn không vượt bản gốc trên cả hai tập cũng cho thấy giới hạn này.

Pilot có 800 / 672 sketch và toàn bộ 17.100 / 12.552 photo, giữ cả bản trùng. Phép thử chính sửa 0 / 2 truy vấn P bằng 0, đồng thời làm hỏng 0 / 1 truy vấn. Chênh lệch mAP so với b là −0,018 [−0,099, 0,075] / −0,070 [−0,205, 0,055] theo bootstrap ghép cặp theo lớp. Lượt chạy lại b khớp mAP gốc trong 0,000003 điểm mỗi split. [Tiêu chí đặt trước](../../../experiments/contrast_lexical_support/study.py) yêu cầu vượt 75 ở cả hai, tăng mAP trung bình so với b, hoán vị và cận không giới hạn, đồng thời không tăng tổng truy vấn có P bằng 0. Không đạt điều kiện tăng mAP. Không chọn một đối chứng khác sau khi xem kết quả và không dùng TU.

[Mã phép chiếu](../../../tf_sbir/contrast_lexical_support.py) · [Ext-1](results/affinity-pilot-sketchy_1.json) · [Ext-2](results/affinity-pilot-sketchy_2.json) · [Xác minh](../../../experiments/contrast_lexical_support/verify.py)

```powershell
python -m experiments.contrast_lexical_support.verify
```

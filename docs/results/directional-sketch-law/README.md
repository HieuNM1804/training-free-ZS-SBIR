# Có cần mô hình hóa cả phân bố của bố cục nét vẽ?

[Hệ số chuẩn hóa](../depth-asymmetry-controls/README.md) cung cấp một số rᵢ trên mỗi vị trí sketch. Quan hệ giữa 49 patch photo ở block 8 có thể đóng vai trò hiệp phương sai của bố cục này. Nếu giả thuyết đúng, hàm mật độ có thể phân biệt các photo tốt hơn phép lấy tích vô hướng. Kiểm định cho kết quả ngược lại. Xét độ nhạy ban đầu của log mật độ cho 675 / 753 lượt trúng mẫu trong top 10. Tích phân trên toàn dải cường độ chỉ đạt 482 / 561.

## Từ phép đo cũ đến dự đoán mới

Gọi B là cơ sở Helmert trực chuẩn cho không gian vuông góc với vector toàn 1 trên 49 vị trí, p = 48. Đặt u = normalize(Bᵀr). Nếu r hằng, quy ước không có bằng chứng. Bỏ biên độ và giá trị trung bình của r giữ lại sự biến thiên theo vị trí.

Phía photo dùng vector đơn vị z mô tả [khoảng cách giữa các patch sau khi loại thành phần vị trí và độ dời](../patch-relation-geometry/README.md). Lập ma trận đối xứng Z có phần trên đường chéo bằng −z, đường chéo bằng 0. Tổng mỗi hàng bằng 0 do đã bỏ các thành phần cộng ở đầu mút. Đặt A = BᵀZB rồi trừ tr(A)I/p để xử lý sai số số học. Đối chứng dùng Gram đã trừ trung bình thay Z và cũng loại phần vô hướng. Với A khác 0, đặt D = A / (−λ nhỏ nhất của A). Ma trận A đối xứng không vết nên có ít nhất một trị riêng âm. Với A bằng 0, dùng D = 0.

Giả sử u là hướng của vector Gaussian trung bình 0 với ma trận hình dạng Σ(t) = I + tD, 0 ≤ t < 1. Mỗi photo cho một giả thuyết riêng, không cần fit. Tại t = 0 ta có hướng đều. Khi t tiến tới 1, ma trận chạm biên suy biến. Theo [angular central Gaussian](https://search.r-project.org/CRAN/refmans/rotasym/html/ACG.html), tỷ số mật độ so với hướng đều có log

```text
ℓ(t) = −½ log det Σ(t) − p/2 log(uᵀ Σ(t)⁻¹ u)
```

So sánh hai dự đoán. Một là điểm chuẩn hóa tại t = 0. Hai là log tích phân của exp(ℓ(t)) trên [0,1] với prior đều. Prior đều là giả định mô hình. Không chọn cường độ theo kết quả truy hồi.

Vì tr(D) = 0 nên ℓ′(0) = p uᵀDu / 2. Dưới hướng đều, phương sai uᵀDu bằng 2 tr(D²) / (p(p+2)). Điểm sau chuẩn hóa là

```text
S = √(p(p+2)/2) uᵀAu / ‖A‖F
```

Đây là đạo hàm giải tích của mật độ theo một tham số vô hướng, không tính gradient qua CLIP. Gọi tᵢⱼ = (Bu)ᵢ(Bu)ⱼ cho i < j và H là phép chiếu bỏ hiệu ứng đầu mút và độ dời. Ở nhánh Z, ‖A‖F = √2 và uᵀAu = −2 zᵀHt. Vì R(r) = −Ht / ‖Ht‖, suy ra

```text
S = √(p(p+2)) ‖Ht‖ cos(R(r), z)
```

Vế phải chỉ thêm hệ số chung của mỗi sketch. Đây là cách diễn giải thống kê của phép đo cũ. Dữ liệu chưa chứng minh giả thiết phân bố đều dưới giả thuyết không. [Công thức và mã](../../../tf_sbir/directional_sketch_law.py) · [Thực nghiệm](../../../experiments/directional_sketch_law/study.py)

## Thử nghiệm tìm đúng photo mẫu

| Phép đo | Ext-1 top 10 toàn gallery | Ext-2 top 10 toàn gallery |
|---|---:|---:|
| Cosine cũ giữa R(r) và z | 675 | 753 |
| Điểm chuẩn hóa tại 0 | 675 | 753 |
| Tích phân mật độ, chính | 482 | 561 |
| Điểm tại 0, Gram | 621 | 688 |
| Tích phân mật độ, Gram | 269 | 305 |
| Điểm tại 0, tráo quan hệ vị trí | 19 | 13 |
| Tích phân mật độ, tráo quan hệ vị trí | 17 | 13 |

So với điểm tại 0, tích phân chính giảm 1,36 [0,73, 2,01] / 1,51 [0,81, 2,29] điểm phần trăm. Trạng thái trúng top 10 của điểm tại 0 và cosine trùng trên mọi truy vấn, cả trong lớp và toàn gallery. Phép đo chỉ kiểm tra cấu trúc. Không vượt điều kiện chạy kết hợp, không thay cấu hình chính hay đo TU.

[Ext-1 ban đầu](results/law-sketchy_1.json) · [Ext-2 ban đầu](results/law-sketchy_2.json) · [Ext-1 sau kiểm tra số học](results/high-sketchy_1.json) · [Ext-2 sau kiểm tra số học](results/high-sketchy_2.json)

## Kiểm tra sai số gần biên suy biến

Ở lượt đầu dùng 16 nút Gauss–Legendre, một số giá trị log tích phân nhánh Gram lệch hơn 2 khi so với 32 nút. Vì vậy tính lại bằng float64 trên mọi cặp với biến đổi t = 1 − v⁴, nhân Jacobian 4v³. Dùng biểu thức v⁴ + (1−v⁴)(1+λ) để tính từng trị riêng khi λ gần −1. So 32 với 64 nút trên toàn bộ ma trận và 128 nút trên 16 truy vấn đầu mỗi 4.096 hàng. Bảng dùng 64 nút.

Từ lần đầu sang lần sửa có 1 / 0 truy vấn đổi trạng thái trúng ở nhánh chính và 3 / 12 ở đối chứng Gram. Giữa 32 và 64 nút đã sửa không trường hợp nào đổi. Sai lệch log mật độ lớn nhất của nhánh chính trên các cặp kiểm tra 64 với 128 nút dưới 0,000003. Sai số số học không giải thích được mức giảm chính. Hướng đều, prior đều và mô hình Gaussian đều có thể không phù hợp. Chưa tách được đóng góp riêng của các giả định này. Lần khởi chạy đầu dừng do sai đường dẫn module trước khi tính điểm, mã sửa ở commit `81084b2`.

[Đổi biến](../../../tf_sbir/directional_quadrature.py) · [Mã tính lại](../../../experiments/directional_sketch_law/accuracy.py)

Hai T4 Kaggle, seed 42, CLIP ViT-B/32 đóng băng, không fit, không nhãn trong thuật toán, mỗi ảnh độc lập. Hai split thăm dò có bốn lớp chung, 14.179 / 12.694 sketch, 17.100 / 12.552 photo kể cả bản sao. Hạng trung bình nếu hòa, tính trúng nếu nhỏ hơn 11. Bootstrap theo lớp 5.000 lần, khoảng 95% chưa hiệu chỉnh cho lựa chọn sau thăm dò.

```powershell
python -m experiments.directional_sketch_law.verify
python -m pytest -q tests/test_directional_sketch_law.py
```

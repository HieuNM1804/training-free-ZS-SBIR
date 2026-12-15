# Cùng bằng chứng vị trí, cập nhật phía nào?

Ở [kiểm tra có điều kiện](condition.md), phần vị trí riêng của từng từ chỉ tăng nhẹ tỷ lệ ảnh nguồn thắng một đối thủ cùng lớp. Ta kiểm tra một khả năng cụ thể. Khi một photo đã dồn hầu hết xác suất vào một tên, một dấu quan sát thêm khó làm tên đó thay đổi. Nếu sketch còn nhiều tên khả dĩ thì cùng dấu có thể tác động mạnh hơn.

## Chỉ thay phía cập nhật

Giữ G, p, y, mọi Cᵥ, từ điển và toàn bộ gallery cố định. Đặt a là phân bố được cập nhật và b là phân bố còn lại. Gọi W là xác suất hai tên trùng nhau. Các công thức dưới đây áp dụng khi Zₐ > 0, điều luôn đúng trong hai pilot này.

```text
Zₐ = Σ aᵢ Cᵢ                    a⁺ᵢ = aᵢ Cᵢ / Zₐ
Wₐ⁺ = Σ a⁺ᵢ bᵢ                 W = Σ aᵢ bᵢ
Wₐ⁺ − W = Covₐ(b, C) / Zₐ
Zᵧ Wᵧ⁺ = Zₚ Wₚ⁺ = Σ pᵢ yᵢ Cᵢ
```

Photo dùng a = y, sketch dùng a = p. Hai hướng có cùng tử số. Cả hai bản đồ kiểm tra C vẫn dùng ảnh photo để tạo các đáp ứng theo từ và sketch để đo độ tương phản. Không đổi vai encoder. Hai đối chứng trên nhánh sketch thay C bằng 1 − C hoặc tráo C giữa 601 từ với cùng hoán vị seed 42.

## Giới hạn thay đổi của điểm

Đặt r = ‖Bᵀ s‖₂. Mỗi bản đồ trừ trung bình và chuẩn hóa có dạng B bᵢ với ‖bᵢ‖₂ ≤ 1. Công thức siêu phẳng cho |Cᵢ − 1/2| ≤ α = arcsin(r)/π. Rút độc lập i và j theo a.

```text
TV(a⁺, a) = E |Cᵢ − Zₐ| / (2 Zₐ)
           ≤ E |Cᵢ − Cⱼ| / (2 Zₐ)
           ≤ (1 − Σ aᵢ²) α / Zₐ
|Wₐ⁺ − W| ≤ (max b − min b) TV(a⁺, a)
```

Bất đẳng thức đầu do tính lồi của trị tuyệt đối. Hiệu biến mất khi i = j, còn lại không quá 2α. Bước cuối dùng việc phần tăng và phần giảm của a có cùng khối lượng TV. Nhân cận với |G| để được giới hạn thay đổi điểm. Khi a chỉ còn một tên hoặc r bằng 0 thì điểm không đổi. Cận trên này có thể lỏng, không chặn mức thay đổi tương đối khi W nhỏ và không chặn trực tiếp biến động hạng.

## Pilot cùng truy vấn và ảnh nguồn

Chỉ dùng mã nguồn ảnh mẫu để đo sau khi đã xếp hạng. Các thống kê cặp thật tính lại với số thực 64 bit từ các phân bố đã mã hóa. Mỗi ô ghi Ext-1 / Ext-2.

| Trung bình trên 800 / 672 cặp | Cập nhật photo | Cập nhật sketch |
|---|---:|---:|
| Xác suất từ lớn nhất trước cập nhật | 0,630 / 0,655 | 0,115 / 0,102 |
| Độ phân tán 1 − Σ aᵢ² | 0,492 / 0,462 | 0,969 / 0,976 |
| Zₐ | 0,579 / 0,581 | 0,502 / 0,497 |
| TV | 0,0385 / 0,0365 | 0,0876 / 0,0912 |
| Trị tuyệt đối thay đổi W | 0,00173 / 0,00146 | 0,01481 / 0,01289 |
| Cận trên trung bình | 0,01526 / 0,01319 | 0,23125 / 0,23583 |

r trung bình 0,529 / 0,519. Chênh lệch trị tuyệt đối thay đổi W nhân 100 là +1,308 [0,961, 1,703] / +1,143 [0,817, 1,507]. Cả 25 / 21 lớp đều có mức thay đổi trung bình lớn hơn khi cập nhật sketch. Đây là thống kê của hai đầu đọc **khác nhau**. Phía sketch có cả phép gộp patch, prior và prompt vẽ, phía photo dùng phân bố sau phản chiếu với prompt ảnh. Chưa thể quy sự chênh lệch cho miền ảnh gốc.

| Tính điểm trên mọi photo | mAP | Thắng trong lớp (%) | Trúng nguồn top 10 | Trượt lớp |
|---|---:|---:|---:|---:|
| WG | 77,124 / 76,354 | 62,418 / 60,703 | 23 / 21 | 58 / 35 |
| Đồng thời | 76,904 / 76,219 | 65,436 / 64,116 | 48 / 40 | 57 / 35 |
| Cập nhật photo | 77,178 / 76,341 | 62,774 / 61,142 | 23 / 24 | 58 / 36 |
| Cập nhật sketch | 76,662 / 76,130 | 65,313 / 63,889 | 38 / 35 | 49 / 33 |
| Sketch, trái dấu | 76,975 / 75,923 | 56,006 / 54,726 | 11 / 19 | 55 / 29 |
| Sketch, tráo từ | 76,962 / 75,899 | 60,107 / 59,642 | 28 / 20 | 53 / 29 |

**Cả hai dự đoán đều đúng trên pilot.** Cập nhật sketch tăng tỷ lệ thắng so với cập nhật photo +2,539 [1,460, 3,782] / +2,747 [1,571, 4,031] điểm phần trăm. Tỷ lệ thắng cũng cao hơn hai đối chứng tráo từ và trái dấu. Đổi lại, mAP thay đổi −0,516 [−0,845, −0,242] / −0,211 [−0,795, 0,353]. Phương án đồng thời vẫn trúng nhiều nguồn hơn. Chỉ số tốt ở cặp thật không đủ để suy ra ưu thế khi phải cạnh tranh với toàn gallery. Không dùng các nhánh này để chọn tham số hay chuyển sang TU.

## Kiểm chứng

[Kế hoạch và mã chạy](../../../experiments/word_spatial_agreement/side.py) ở `0f39477`. [Tính điểm và kiểm tra cận](../../../tf_sbir/spatial_condition_side.py) · [Ext-1](results/side-pilot-sketchy_1.json) · [Ext-2](results/side-pilot-sketchy_2.json).

```text
python -m experiments.word_spatial_agreement.verify_side
```

Kiểm tra độc lập từ NPZ đối chiếu lại các hàng WG, đồng thời và cập nhật photo với pilot trước, các đồng nhất thức trên cặp thật, giá trị cận và ảnh hưởng khi đổi phía. Sai số các đồng nhất thức trên toàn gallery dưới 3 × 10⁻⁷. Khoảng 95% lấy mẫu lại theo lớp, có điều kiện trên cùng gallery, chưa hiệu chỉnh nhiều phép thử.

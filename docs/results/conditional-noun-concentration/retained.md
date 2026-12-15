# Mức đồng ý còn lại khi giữ cách gọi tên của photo

Trong [phép đối chiếu cùng W](README.md), photo đúng thường có thay đổi độ tập trung nhỏ hơn tính theo log(C/Cᵧ). Giả thuyết tiếp theo là phần xác suất buộc phải chuyển giữa các tên sau khi so với sketch có thể làm khớp nhầm. Cần phân biệt mức độ tập trung và **từng tên** thay đổi ra sao.

## Phép đo

Dùng lại p, y và rᵢ = pᵢ yᵢ / W. Coi r như kết quả đặt thêm điều kiện trùng tên lên y. Đây là mô hình rút tên giả định. Các xác suất của CLIP chưa được hiệu chuẩn theo nhãn. Với TV là một nửa khoảng cách L1, đặt

```text
R = W (1 − TV(y,r)) = W Σ min(yᵢ,rᵢ) = Σ yᵢ min(W,pᵢ)
```

Nếu p đồng đều, r=y và R=W. Nếu y dồn vào đúng một tên thì R cũng bằng W với mọi p. Khi R nhỏ, phần xác suất đã chuyển là W−R. Dùng GR làm ứng viên chính, hệ số G như [lượt đầu](README.md). Không thêm tham số. Dùng giao histogram có tiền lệ từ [Swain và Ballard](https://www.cs.utexas.edu/~dana/Swain1.pdf). Việc đối chiếu phân bố trước và sau khi có thêm bằng chứng cũng đã được nghiên cứu trong [kiểm tra độ xung đột với prior](https://iora.nus.edu.sg/wp-content/uploads/2021/02/Checking-for-prior-data-conflict-using-prior-to-posterior-divergences.pdf). Thử nghiệm ở đây kiểm tra vai trò của phần trùng tên còn lại trong SBIR.

## Pilot đã định trước

Giữ nguyên 800 / 672 truy vấn thăm dò, toàn bộ gallery. Các hàng dưới đều nhân với G. BC(u,v) = Σ √(uᵢvᵢ) và I(u,v) = Σ min(uᵢ,vᵢ). Hàng sắp theo hạng giữ các xác suất nhưng cho phép ghép lại tên tốt nhất. Hoán vị cố định seed 42 chỉ tác động đến y trong phép so với r. Trượt là không có photo đúng lớp trong top 100 / 200. Cột thắng đo ảnh nguồn so với mọi ảnh khác cùng lớp.

| Bằng chứng | mAP Ext-1 / Ext-2 | Thắng (%) | Trượt |
|---|---:|---:|---:|
| W | 77,124 / 76,354 | 62,418 / 60,703 | 58 / 35 |
| R | 75,848 / 76,855 | 61,595 / 59,686 | 65 / 40 |
| W−R | 72,182 / 68,646 | 58,533 / 59,780 | 39 / 22 |
| W I(p,r) | 75,546 / 72,343 | 62,739 / 61,330 | 33 / 19 |
| W I(p,y) | 76,086 / 72,472 | 61,539 / 60,817 | 37 / 20 |
| W BC(y,r)² | 76,410 / 76,716 | 61,911 / 60,226 | 61 / 37 |
| W C | 72,589 / 76,038 | 60,493 / 59,365 | 64 / 41 |
| W I(sort y,sort r) | 76,580 / 76,651 | 61,663 / 59,896 | 63 / 39 |
| W I(hoán vị y,r) | 53,546 / 53,063 | 55,005 / 56,274 | 37 / 4 |
| W BC(p,y)² | 75,918 / 72,298 | 61,364 / 61,096 | 36 / 20 |
| W Cᵧ | 69,897 / 75,371 | 59,343 / 57,846 | 83 / 50 |

Lưu ý W BC(y,r)² = (Σ yᵢ √pᵢ)². Đối chứng này cũng thay đổi độ sắc của phân bố sketch, nên riêng kết quả của nó không xác nhận cơ chế.

**Không đạt điều kiện chạy đủ.** Trên ảnh nguồn giữ lại trung bình 76,82% / 77,36% khối lượng W. So với WG, mAP của GR thay đổi −1,275 [−2,322, −0,446] / +0,501 [−0,551, 1,542] điểm. Trung bình giảm 0,387 điểm và thêm 12 lượt trượt. Cả hai split giảm tỷ lệ thắng cùng lớp. Ghép đúng tên hơn hẳn ghép ngẫu nhiên nhưng thua đối chứng theo hạng 0,732 điểm ở Ext-1. Do đó chưa thể quy lợi ích ở Ext-2 cho việc giữ đúng từng tên. Không chọn biến thể thay thế hoặc chấm TU.

[Mã chấm](../../../experiments/conditional_noun_concentration/retained.py) · [Công thức](../../../tf_sbir/retained_name_mass.py) · [Ext-1](results/retained-pilot-sketchy_1.json) · [Ext-2](results/retained-pilot-sketchy_2.json) · [Kiểm tra đổi dấu](change.md)

```text
python -m experiments.conditional_noun_concentration.verify_retained
```

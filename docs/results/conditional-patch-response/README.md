# Hướng thay đổi của attention có giúp tìm ảnh không?

[Chênh lệch giữa hai lần đọc patch](../patch-write-compensation/README.md) cho tương quan cao giữa các vector trung bình lớp theo từ ở hai miền. Khi áp dụng cho từng ảnh, kết quả kém hơn đầu đọc gốc. Đối chứng giữ **toàn bộ thông điệp cuối sau khi chặn lần đọc trước** lại cho mAP ảnh–ảnh cao hơn. Đó là phát hiện thăm dò riêng, cần được kiểm tra trên phần còn lại của Sketchy.

## Phép so sánh

Hai trạng thái CLS khác nhau ở việc block 11 có nhận thông điệp từ các patch hay không. Gọi m₁, m₀ là đóng góp từ patch vào đầu ra attention của CLS tại block 12 khi có và khi không nhận. Patch key và value giống hệt nhau. Lấy x = m₀ − m₁ rồi áp dụng phần tuyến tính của đầu đọc cuối, gồm trừ trung bình tọa độ, nhân gain LayerNorm và chiếu. Chuẩn hóa vector đơn vị nên hai mẫu số dương của [thành phần attention](../patch-write-compensation/README.md) không ảnh hưởng đến hướng. Với từng đầu đọc, trừ trung bình và chuẩn hóa theo cùng quy tắc của phương pháp chính trên 4.096 photo seen không nhãn. Chỉ dùng các ảnh seen này để tính ma trận biến đổi của từng cấu hình.

Ở mỗi head, viết trọng số patch là s p, với s là tổng mức chú ý dành cho patch, p là phân bố trên 49 vị trí. Đổi cả s và p cho hai thành phần cộng đúng bằng thay đổi trước chiếu.

```text
s₀ p₀ − s₁ p₁ = (s₀ − s₁)(p₀ + p₁)/2 + (s₀ + s₁)(p₀ − p₁)/2
```

Giữ từng thành phần riêng để kiểm tra cơ chế. Hai thành phần không còn cộng được sau khi chuẩn hóa độc lập. Trên cả hai split, chuẩn trung bình của m₀ − m₁ ở photo gần gấp đôi ở sketch, 1,296 so với 0,642 và 1,226 so với 0,582. Độ lớn khác nhau không đảm bảo hướng chứa thông tin tốt.

## Pilot trên gallery đầy đủ

Dùng cosine của vector sau chuẩn hóa cho cột ảnh–ảnh. Cột kết hợp thay riêng cosine này trong [phương pháp chính](../local-lexical-agreement/README.md). Xác suất từ, B1, dữ liệu, siêu tham số và hiệp phương sai của cấu hình chính giữ nguyên.

| Tín hiệu thay thế | mAP ảnh–ảnh Ext-1 / Ext-2 | mAP kết hợp Ext-1 / Ext-2 | Số trúng mẫu top 10 kết hợp |
|---|---:|---:|---:|
| Gốc, m₁ chiếu trực tiếp | 65,716 / 65,784 | 76,541 / 75,905 | 16 / 16 |
| m₁ qua phần tuyến tính | 65,682 / 65,822 | 76,517 / 75,881 | 16 / 17 |
| m₀ − m₁ | 50,651 / 59,283 | 73,817 / 75,355 | 24 / 26 |
| Chỉ phần tổng mức chú ý | 52,842 / 59,326 | 74,525 / 75,592 | 27 / 18 |
| Chỉ phần vị trí | 42,725 / 53,301 | 72,248 / 74,442 | 21 / 17 |
| m₀ qua phần tuyến tính | 67,835 / 67,025 | 76,545 / 76,049 | 20 / 17 |

Mức thay đổi mAP khi dùng m₀ − m₁ trong cấu hình kết hợp là −2,724 [−4,502, −1,110] / −0,550 [−1,629, 0,619]. Dù tăng số trúng mẫu, giả thuyết chính không qua tiêu chí được ghi trước. Không chấm TU. Với đối chứng m₀, chỉ xét ảnh–ảnh thì mức thay đổi là +2,119 [0,036, 4,365] / +1,241 [0,097, 2,695]. Khi kết hợp thì còn +0,004 [−0,337, 0,329] / +0,144 [−0,136, 0,480], số trượt tăng từ 56 / 35 lên 57 / 37. Các khoảng 95% lấy mẫu lại theo lớp 5.000 lần, chưa hiệu chỉnh nhiều phép thử. Không dùng những khoảng này làm bằng chứng xác nhận một đối chứng phát hiện sau khi chạy.

[Công thức](../../../tf_sbir/conditional_patch_response.py) · [Mã chạy](../../../experiments/conditional_patch_response/study.py) · [Ext-1](results/pilot-sketchy_1.json) · [Ext-2](results/pilot-sketchy_2.json). Cùng quy tắc chọn pilot theo hash 32 bản vẽ mỗi lớp, 800 / 672 sketch. Giữ đủ 17.100 / 12.552 photo. Hai T4 Kaggle, seed 42, CLIP ViT-B/32 đóng băng, không gradient, không thêm ảnh, không thích nghi theo gallery. Kiểm tra trùng từng AP và precision của mốc gốc với pilot cũ trong sai số 10⁻⁶.

```powershell
python -m experiments.conditional_patch_response.verify
python -m pytest tests/test_conditional_patch_response.py -q
```

# Hệ số chuẩn hóa ở mỗi vị trí mang bao nhiêu thông tin về nét vẽ?

Trong bài toán tìm lại đúng photo mẫu, có thể thu gần hết kết quả của cách đọc sketch trước block 1 bằng **49 số**. Mỗi số là nghịch đảo độ lệch chuẩn có epsilon của một patch ở đầu vào LayerNorm. Photo vẫn dùng các vector sau block 8. Trên Ext-1, hai cách cùng tìm đúng mẫu trong top 10 ở 633 truy vấn. Trên Ext-2, con số này là 714. Độ tương phản RGB đơn giản cũng cho kết quả gần tương đương về số lượt trúng. Điều này thu hẹp phần có thể quy cho đặc trưng CLIP học được ở phía sketch.

| Phép đọc sketch | Số trúng Ext-1 | Số trúng Ext-2 |
|---|---:|---:|
| Đầu ra conv1 cộng vị trí | 37 | 59 |
| Chuẩn hóa hướng, bỏ hệ số học và độ lệch | 665 | 757 |
| LayerNorm với gain gốc và mẫu số chung cho cả ảnh | 37 | 60 |
| Đổi chỗ các mẫu số giữa các patch | 44 | 60 |
| Chỉ nghịch đảo mẫu số từng patch | 675 | 753 |
| LayerNorm nguyên bản, bỏ embedding vị trí ở đầu đọc chẩn đoán | 679 | 763 |
| LayerNorm nguyên bản, đủ vị trí và 768 chiều | 676 | 769 |
| Trung bình từng kênh RGB, ba số mỗi patch | 596 | 626 |
| Phương sai RGB nội patch | 637 | 674 |
| Căn bậc hai phương sai RGB nội patch | 671 | 745 |

Dùng [cùng phép đọc khoảng cách đã loại thành phần cộng theo vị trí và độ dời](../relation-origin/README.md). RGB ở đây là đối chứng trên pixel gốc. Phương sai tính trong từng kênh rồi lấy trung bình ba phương sai, hoàn toàn giữ màu. Mọi can thiệp vào token chỉ nằm trong đầu đọc phụ. Các điểm số không phụ thuộc ảnh khác trong tập test.

So với 49 hệ số chuẩn hóa, vector đầy đủ tìm lại thêm 43 / 55 trường hợp và mất 42 / 39 trường hợp. Chênh lệch tổng chỉ +0,007 [−0,110, 0,133] và +0,126 [−0,054, 0,317] điểm phần trăm. So sánh 49 hệ số với độ lệch chuẩn RGB cũng cho khoảng chứa 0, chênh lệch +0,028 [−0,189, 0,212] và +0,063 [−0,194, 0,313]. Các kết quả này chưa chứng minh hai phép đọc tương đương. Chỉ có 586 / 664 trường hợp trúng chung giữa vector đầy đủ và độ lệch chuẩn RGB.

## Vì sao tín hiệu chung của một ảnh có thể xuất hiện trong quan hệ giữa hai vị trí?

Với từng patch i, gọi xᵢ là vector sau conv1 cộng embedding vị trí, đã trừ trung bình theo chiều đặc trưng. Đặt C là phép trừ trung bình này. Hệ số nhân γ, epsilon và 768 tọa độ đều đúng như ln_pre. Viết

```text
rᵢ = (‖xᵢ‖² / 768 + ε)^(−1/2)
bᵢ = C(γ ⊙ xᵢ)        μ = meanᵢ bᵢ        δᵢ = bᵢ − μ
tᵢ = rᵢ μ + rᵢ δᵢ
```

Độ lệch học được của LayerNorm cộng cùng một vector lên mọi patch, triệt tiêu trong khoảng cách. Khi tất cả rᵢ bằng nhau, μ cũng triệt tiêu. Khi chúng khác nhau, riêng thành phần chung tạo khoảng cách ‖μ‖²(rᵢ − rⱼ)². Sau chuẩn hóa cả vector quan hệ, chỉ cần các rᵢ để tính hướng của thành phần này.

Tách tích vô hướng tᵢᵀtⱼ thành ba phần. Áp dụng cùng phép chiếu tuyến tính lên 1.176 cạnh và chia **cả ba cho chuẩn của tổng**. Phần bình phương chuẩn từng đầu mút đã bị phép chiếu loại. Lấy tích với vector quan hệ photo block 8. Tổng ba điểm khôi phục điểm ban đầu. Lấy điểm mẫu trừ trung bình photo khác cùng lớp, sau đó lấy trung bình theo truy vấn.

| Thành phần của chênh lệch | Ext-1 | Ext-2 |
|---|---:|---:|
| rᵢrⱼ ‖μ‖² | +0,10150 | +0,10135 |
| rᵢrⱼ μᵀ(δᵢ + δⱼ) | −0,03057 | −0,03459 |
| rᵢrⱼ δᵢᵀδⱼ | +0,04020 | +0,04380 |
| Tổng | 0,11114 | 0,11055 |

Thành phần chung chiếm 91,33% [90,46, 92,16] và 91,67% [90,57, 92,81] của chênh lệch trung bình này. Sai số tái lập lớn nhất theo truy vấn dưới 1,3 × 10⁻⁸. Đây là phân rã có dấu. Phần tương tác âm bù đáng kể phần riêng, vì vậy tỷ lệ 91% không đo phần phương sai được giải thích, tỷ lệ lỗi hay mức tăng mAP.

Bỏ μ ở tử số, giữ rᵢ như cũ, sau đó chuẩn hóa lại phần riêng cho 653 / 688 lượt trúng. Dùng riêng phần tương tác có dấu cho 9 / 8. Nếu tách theo trục μ và phần vuông góc trong không gian token, tích chéo giữa hai phần bằng 0. Khi tính điểm riêng sau chuẩn hóa, trục μ cho 662 / 742 và phần vuông góc cho 648 / 685. Nhiều hướng khác nhau vẫn có chung hệ số rᵢ. Không thể kết luận chỉ có một đường duy nhất chứa tín hiệu nét vẽ.

[Mã phân rã](../../../tf_sbir/patch_denominator.py) · [Thực nghiệm hai chiều](../../../experiments/depth_asymmetry_controls/denominator.py) · [Ext-1](results/denominator-sketchy_1.json) · [Ext-2](results/denominator-sketchy_2.json)

## Phép loại ảnh hưởng lưới có thực sự cần?

Cột 0 × 8 đọc sketch sớm và photo sâu. Chiều 8 × 0 đảo vai trò độ sâu. Các ô là số lượt có đúng photo mẫu trong top 10 toàn gallery Ext-1 / Ext-2. Mỗi cách đọc được đánh giá riêng.

| Hình học | 0 × 8 | 8 × 0 | 8 × 8 | 0 × 0 |
|---|---:|---:|---:|---:|
| Khoảng cách bình phương gốc | 299 / 320 | 128 / 131 | 560 / 618 | 149 / 219 |
| CKA tuyến tính | 632 / 661 | 106 / 148 | 453 / 516 | 197 / 254 |
| Bỏ thành phần cộng ở hai đầu | 623 / 692 | 98 / 129 | 412 / 475 | 206 / 266 |
| Bỏ tiếp 83 chiều độ dời trên lưới tráo | 615 / 678 | 101 / 133 | 412 / 476 | 208 / 261 |
| Bỏ tiếp 83 chiều độ dời thực | 676 / 769 | 99 / 126 | 470 / 528 | 222 / 282 |

Sự bất đối xứng giữa 0 × 8 và 8 × 0 cũng xuất hiện với CKA. Phần tăng của phép chiếu so với CKA ở 0 × 8 là +0,31 [−0,17, 0,78] và +0,85 [0,35, 1,37] điểm phần trăm. So với đối chứng loại cùng số chiều trên lưới tráo, tăng +0,43 [0,18, 0,68] và +0,72 [0,41, 1,01]. Đối chứng này chỉ thay định nghĩa độ dời. Nếu tráo quan hệ giữa token và tọa độ khi đọc riêng sketch, số trúng còn 21 / 15. Nếu tráo riêng photo còn 17 / 19. Cần thận trọng khi chuyển kết quả sang hình vẽ từ trí nhớ, ảnh có đối tượng ở vị trí khác hoặc miền không có bố cục chung.

[Đối chứng](../../../tf_sbir/depth_asymmetry_controls.py) · [Mã chấm](../../../experiments/depth_asymmetry_controls/study.py) · [Ext-1](results/controls-sketchy_1.json) · [Ext-2](results/controls-sketchy_2.json)

## Giới hạn về novelty và giao thức

[STRAD](https://arxiv.org/pdf/1911.13251) đã học phép tách bất đối xứng giữa cấu trúc và diện mạo. [Geometry and Dynamics of LayerNorm](https://arxiv.org/pdf/2405.04134) mô tả phép chiếu, thay đổi độ lớn và biến đổi affine. [On the Expressivity Role of LayerNorm](https://arxiv.org/pdf/2305.02582) tách vai trò chiếu và chuẩn hóa. Kết quả riêng ở đây là liên hệ có thể đo giữa nghịch đảo mẫu số, sự biến đổi của thành phần chung thành quan hệ cặp patch và thứ hạng photo mẫu. Chưa chứng minh tính mới tuyệt đối của nhận xét này.

Hai T4 trên Kaggle, CLIP ViT-B/32 đóng băng, seed 42, không gradient. Dùng đủ 14.179 / 12.694 truy vấn và 17.100 / 12.552 photo, giữ từng bản sao. Nhãn và ID chỉ dùng đo sau khi tính điểm. Độ lệch tọa độ lớn nhất giữa hai lượt chạy block 8 là 1,05 × 10⁻⁵. Không có thay đổi trạng thái trúng top 10 cho cặp 0 × 8 và 8 × 0. Hạng lấy trung bình khi hòa, tính trúng nếu nhỏ hơn 11. Các khoảng 95% bootstrap theo lớp 5.000 lần, chưa hiệu chỉnh theo thăm dò. Cả hai split Sketchy đã được sử dụng và có bốn lớp chung. Không thay phương pháp chính, k, β hay chạy TU theo kết quả chẩn đoán.

```powershell
python -m experiments.depth_asymmetry_controls.verify
python -m pytest -q tests/test_patch_denominator.py
```

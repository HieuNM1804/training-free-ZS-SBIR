# Khi tráo mọi tên, phần nào của tín hiệu vị trí còn lại?

Khi [lấy trung bình điểm theo mọi hoán vị](vote.md), mỗi trục từ đóng góp như nhau. Việc gắn một trục với một tên cụ thể biến mất. Tuy nhiên **cả tập trục** vẫn được tạo ra từ từ điển thật, ảnh thật và điểm gốc do photo chọn. Ta có thể thay từ điển bằng các hướng chỉ khớp hai mômen đầu hay bỏ hẳn từ khỏi phép đo vị trí không?

## Từ 601 trục về một ma trận 3 × 3

Viết F = BᵀX, với X là 49 phần đóng góp sau khi loại phần phân bổ theo độ lớn và mặt phẳng của [hai đầu mút CLIP](../sketched-word-switch/plane.md). Với tᵢ là vector prompt photo, đặt μ₀ = Σᵢ y₀ᵢ tᵢ. Xác suất y₀ lấy từ đầu ra cuối khi **chặn 49 thông điệp patch đến CLS tại attention cuối**. Vẫn có đường tự chú ý CLS, MLP cuối và chuẩn hóa. Đây không phải đầu ra block 11.

```text
bᵢ = normalize(F(tᵢ − μ₀))
M  = Σᵢ bᵢ bᵢᵀ / 601
x  = Bᵀs
A  = (3 xᵀ M x − xᵀx) / 2
```

A là trung bình theo 601 trục của điểm tương phản hướng. Trên pilot, điểm kỳ vọng sau hoán vị là WG(1 + A). Toàn bộ hai split dùng A riêng lẻ để xếp hạng, không nhân WG. Phép đo đó có thể dùng mọi giá trị âm của A.

## Hai can thiệp độc lập vào phân bố hướng

Từ điển có trung bình t̄ và hiệp phương sai C với mẫu số 601. Gọi d = F(t̄ − μ₀). Với ξ là vector Gaussian ba chiều, dùng M = E[ξξᵀ / (ξᵀξ)]. Thay hiệp phương sai ở đầu vào bằng σ²I, trong đó σ² = tr(C)/512, hoặc giữ C. Dịch trung bình ở đầu ra một lượng d hoặc giữ 0. Bốn trường hợp này cho phép đo hiệu ứng của mỗi can thiệp theo hai thứ tự.

| Ký hiệu | Trung bình | Hiệp phương sai | Còn cần thông tin từ vựng ở phần vị trí? |
|---|---|---|---|
| Cầu | 0 | σ²FFᵀ | Không. σ² triệt tiêu sau chuẩn hóa. |
| Hiệp phương sai | 0 | FCFᵀ | Hai mômen của tập prompt |
| Cầu dịch | d | σ²FFᵀ | d và quy mô của từ điển |
| Gaussian dịch | d | FCFᵀ | d và hai mômen của tập prompt |

Hai đối chứng khác dùng trực tiếp 601 từ trừ t̄ thay cho μ₀, hoặc chỉ dùng trục chuẩn hóa của d. Tất cả dùng cùng các tensor CLIP gốc. Với phép đo cầu, chỉ **hạng vị trí** độc lập từ điển. Điểm kết hợp vẫn dùng WG.

### Tích phân không lấy mẫu

[Dürre, Tyler và Vogel, mệnh đề 3](https://arxiv.org/pdf/1512.02863#page=3) cho công thức với tâm 0. Trong [phân tích hướng trước đây](../../../tf_sbir/contrast_direction_law.py), phương pháp này được dùng cho hướng truy vấn attention. Ở đây cần kiểm tra cả dịch tâm. Với ξ có trung bình d và hiệp phương sai V, dùng 1/z = ½∫₀^∞ exp(−tz/2) dt cho z = ξᵀξ. Hoàn thành bình phương trong mật độ Gaussian cho ma trận Aₜ = (I + tV)⁻¹, trung bình Aₜd và hiệp phương sai AₜV. Khi đó

```text
wₜ = exp(−t dᵀ Aₜ d / 2) / sqrt(det(I + tV))
M  = ½ ∫₀^∞ wₜ [AₜV + (Aₜd)(Aₜd)ᵀ] dt
```

Đây là phép tính mômen chuẩn hóa của phân bố Gaussian đã chọn. Dùng nó thay cho phân bố rời rạc trên từ điển là xấp xỉ cần đo sai số. Không tuyên bố mới cho công thức tích phân. Mã chéo hóa V, đổi biến t = (u/(1−u))² và dùng Gauss–Legendre 64 điểm. Đối chiếu 128 điểm trên mỗi ảnh, sai khác cực đại dưới 2 × 10⁻¹². Kiểm thử riêng tâm 0, dịch tâm với V = 0, đổi tỷ lệ và mô phỏng tổng hợp 150.000 lượt với seed 42. Không thêm nhiễu khi xử lý ảnh.

## Độ khớp bản đồ và chất lượng hạng

MSE là trung bình trên mỗi photo của **bình phương chuẩn Frobenius** so với M thực, không chia thêm cho chín phần tử. Thắng nguồn xét 99 đối thủ cùng lớp cũng có sketch. Hai cột đầu dùng toàn bộ dữ liệu hai split. Hai cột cuối chỉ dùng 800 / 672 sketch pilot, chấm WG(1 + A) trên toàn bộ gallery. Các cặp số là Ext-1 / Ext-2.

| Mô hình trục | MSE | Thắng nguồn (%) | mAP pilot | Trúng nguồn pilot top 10 |
|---|---:|---:|---:|---:|
| Từ điển thực | 0 / 0 | 57,999 / 58,998 | 77,105 / 76,389 | 26 / 29 |
| Từ điển trừ trung bình chung | 0,03060 / 0,03525 | 57,343 / 59,103 | 77,120 / 76,491 | 32 / 31 |
| Cầu | 0,03969 / 0,04520 | **59,514 / 60,790** | 77,125 / 76,397 | 34 / 37 |
| Hiệp phương sai | 0,03041 / 0,03481 | 57,088 / 58,953 | 77,122 / 76,494 | 30 / 31 |
| Cầu dịch | 0,00966 / 0,00975 | 59,322 / 59,964 | 77,105 / 76,336 | 32 / 31 |
| Gaussian dịch | 0,00229 / 0,00243 | 57,856 / 59,024 | 77,107 / 76,460 | 28 / 30 |
| Chỉ trục d | 0,36469 / 0,35828 | 54,462 / 54,706 | 76,945 / 76,110 | 46 / 36 |

**Dự đoán 1 và 2 đạt.** Khi đi từ cầu sang Gaussian dịch, dịch tâm đóng góp 0,02908 / 0,03391 mức giảm sai số, thay hiệp phương sai đóng góp 0,00833 / 0,00886. Tính theo hai thứ tự. Hiệu ứng dịch lớn hơn trên 56,30% / 59,86% photo. Gần đúng ma trận trung bình sau hoán vị phụ thuộc nhiều vào vị trí gốc mà đầu đọc chọn trước khi cộng thông điệp cuối.

**Dự đoán 3 bị bác bỏ một phần.** Gaussian dịch giữ 98,22% / 100,28% lợi thế trên mức 50% của phép đo từ điển. Chênh lệch với từ điển −0,143 [−0,335, 0,042] / +0,026 [−0,123, 0,188] điểm phần trăm. Tuy nhiên phương án cầu cao hơn Gaussian dịch 1,658 [0,761, 2,588] / 1,767 [0,965, 2,593] điểm phần trăm. Khoảng 95% lấy mẫu lại theo lớp trên cùng gallery. Tái tạo cách từ điển ưu tiên hướng không đồng nghĩa với khôi phục đặc điểm phân biệt từng vật thể. Cầu vẫn thấp hơn mức 70,661% / 69,706% của [năng lượng chiếu toàn bộ](../spatial-evidence-crossover/parts.md). Cần giữ đối chứng đó.

**Giới hạn.** Đây là phép thử sau khi thấy tín hiệu còn lại ở đối chứng hoán vị. Không dùng bảng pilot này để chọn ứng viên. Không có kết quả TU nào cho nhánh này. Việc khớp hai mômen không tái tạo được từng hướng từ và không chứng minh có thể bỏ phần B1.

[Tạo mômen](../../../experiments/conditional_spatial_axis/null_capture.py) ở `579f3402` · [Chấm](../../../experiments/conditional_spatial_axis/null_probe.py) ở `afeeb852` · [Tích phân](../../../tf_sbir/spatial_axis_null.py) · [Ext-1](results/origin-sketchy_1.json) · [Ext-2](results/origin-sketchy_2.json)

```text
python -m experiments.conditional_spatial_axis.verify_null
```

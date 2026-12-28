# P202 · Bias chi phối độ nhạy của sketch với cách đọc xác suất

**Bác bỏ giả thuyết residual CLS chi phối.** Ext‑1 phát triển, 14.179 sketch, 17.100 photo, 25 lớp. Kaggle offline, CLIP ViT-B/32 đóng băng, fixed-prefix 49 patch, một bộ 32.875 token, một cosine. R dùng căn xác suất, U dùng xác suất chuẩn hóa L2. FP đọc trực tiếp thông điệp. Route giữ cả bias, residual CLS và MLP. Photo dùng RFP trừ khi tên ghi onRoute hoặc Best201.

Gọi G là mAP U trừ mAP R khi chỉ đổi biểu diễn xác suất của sketch. Đổi cả hai đường ảnh từ FP sang Route làm G đổi 13,528 điểm. Phân rã ghép lớp theo hai thứ tự cho phần sketch 14,495 [12,204, 16,820] và photo −0,967 [−2,000, 0,040].

Với photo RFP, G đổi 15,272 vì R giảm 17,438 và U giảm 2,166 điểm. Chia theo sáu thứ tự can thiệp, bias đóng góp 9,239 [7,419, 10,889], MLP 4,519 và CLS 1,514. Hai trong bốn tác động CLS trái dấu dự đoán. Chưa tách dịch trước MLP khỏi dịch LayerNorm cuối. MLP thiếu cả bias và CLS là trạng thái ngoài phân bố, nên cần xem cả từng cạnh của bảng.

| Cấu hình | mAP@all | mAP@200 |
|---|---:|---:|
| CLIP | 30,161 | 42,341 |
| FP | 69,159 | 77,421 |
| Qproj | 70,186 | 78,325 |
| P01 | 70,326 | 78,678 |
| Psham | 70,353 | 78,495 |
| RFP | 75,318 | 77,222 |
| UFP | 73,031 | 75,095 |
| RBias | 66,409 | 69,284 |
| UBias | 71,685 | 74,006 |
| RCLS | 73,112 | 75,937 |
| UCLS | 75,025 | 77,096 |
| RCLSBias | 66,029 | 69,054 |
| UCLSBias | 72,837 | 75,254 |
| RMLP | 17,895 | 19,803 |
| UMLP | 19,457 | 22,024 |
| RBiasMLP | 53,103 | 56,678 |
| UBiasMLP | 66,271 | 69,371 |
| RCLSMLP | 61,480 | 64,742 |
| UCLSMLP | 62,561 | 64,319 |
| RRoute | 57,880 | 62,074 |
| URoute | 70,865 | 74,214 |
| RFPonRoute | 76,763 | 79,489 |
| UFPonRoute | 74,286 | 76,889 |
| RRouteonRoute | 61,129 | 72,919 |
| URouteonRoute | 72,371 | 76,762 |
| Best201 | 75,783 | 78,800 |

RFPonRoute được quan sát sau chấm. Hơn CLIP 46,602, Psham 6,410 và Best201 0,980 [−0,097, 2,019], tăng 16 lớp. Không đạt +2 với đối chứng cùng tài nguyên. Giảm 0,475 điểm sửa lỗi sâu chung so Best201 theo mẫu. Không có đối chứng bỏ chữ đúng đường bất đối xứng trong lượt này. Không chọn để chuyển giao.

| So với | Cặp sửa | Cặp hỏng | Dương vào 200 | Dương ra 200 |
|---|---:|---:|---:|---:|
| CLIP | 28682825438 | 3489507937 | 1678132 | 619056 |
| FP | 4904542010 | 3166541156 | 1014982 | 920455 |
| RFP | 2443749060 | 3062511209 | 989180 | 930475 |

## Độ bất định và giới hạn

CI95 ghép lớp, seed 42 với 10.000 lượt. RFPonRoute có AP cao hơn RFP dù làm hỏng nhiều cặp hơn số sửa. Dương vào top 200 nhiều hơn số ra 58.705. Chưa có đếm cặp trực tiếp giữa cấu hình này và Best201, không suy từ hiệu hai tổng. Chỉ số 3, 5, 7 trong effects.json lần lượt là phần sửa lỗi sâu chung, biên thô và phần thắng của ảnh nguồn. Phân tích sau chấm trên P201 trong triage.json cho trần 76,940 khi giữ photo UFP và chọn tốt nhất giữa hai cách đọc sketch bằng nhãn. Trần này không áp dụng cho biểu diễn mới.

Hai T4 chạy 6.343 và 6.115 giây cho 26 cấu hình, đỉnh chỉ mục 10.058.631.680 byte mỗi GPU. 142 phần khớp với hai tệp đầy đủ. Với 10 cấu hình chung P201, sai lệch lớn nhất của AP, P@100, AP@200 và số trúng trong top 200 bằng 0. Điểm khớp khi đảo gallery trong thử nghiệm, thứ tự KD có sai khác do hòa ở 26 phép so sánh top 200. AP và AP@200 của các ca thử giữ nguyên. Không xác nhận bất biến tuyệt đối.

Bước kế tiếp tách dịch attention và dịch LayerNorm cuối, sau đó kiểm tra cơ chế thay đổi thứ hạng từ và độ phân tán logit. Không dùng kết quả này để chỉnh nhiệt độ.

# Khi biết đúng tên, sửa ở sketch hay photo giúp nhiều hơn?

[Thiết kế ead6ed26](NAME_EXCHANGE_PROTOCOL.md) · [Mã 1e717638](patchstudy/name_exchange.py) · [Ext-1](patchstudy/name_exchange_1.json) · [Ext-2](patchstudy/name_exchange_2.json) · [Mốc không nhãn](MATCHED_BASELINES_RESULTS.md)

**Không ưu tiên sắp lại 32 từ đầu của photo.** Trên P376 bốn bản, nếu biết tên lớp ở bước đánh giá, đổi chỗ tên với từ đứng đầu chỉ khi tên đã ở trong 32 từ đầu giúp photo +1,05 / +0,64 điểm mAP. Làm cùng việc bên sketch cho +1,49 / +1,52. Hiệu photo trừ sketch âm ở Ext-1 và chưa rõ ở Ext-2. Dự đoán ban đầu photo hưởng lợi nhiều hơn đã không qua kiểm tra.

**Tất cả hàng can thiệp dùng đáp án và không phải kết quả của phương pháp truy hồi.** Chỉ hai hàng trước can thiệp chấm được khi không biết nhãn. Giữ riêng nền P376 gốc và P376 bốn bản, không dùng FP làm mốc cho các hiệu này.

## Đối chứng chính trên P376 bốn bản

| Can thiệp giả định | Ext-1 mAP@all | Δ so bốn bản | Ext-2 mAP@200 | Δ so bốn bản |
|---|---:|---:|---:|---:|
| Trước can thiệp | 78,619 | — | 78,900 | — |
| S · sketch | 80,106 | +1,49 [1,07 đến 1,98] | 80,417 | +1,52 [0,91 đến 2,23] |
| P · photo | 79,671 | +1,05 [0,73 đến 1,40] | 79,538 | +0,64 [−0,82 đến 2,55] |
| SP · cả hai | 81,074 | +2,45 [1,82 đến 3,18] | 81,539 | +2,64 [1,06 đến 4,79] |
| X · photo đề cử cho sketch | 89,657 | +11,04 [8,20 đến 14,23] | 93,052 | +14,15 [9,03 đến 20,02] |
| X ngoài · chỉ khi sketch bỏ sót | 88,428 | +9,81 [7,17 đến 12,83] | 91,779 | +12,88 [7,84 đến 18,73] |
| S · mọi hạng | 90,353 | +11,73 [8,85 đến 14,97] | 93,649 | +14,75 [9,55 đến 20,70] |
| P · mọi hạng | 83,240 | +4,62 [2,79 đến 7,12] | 80,074 | +1,17 [−0,22 đến 3,15] |
| SP · mọi hạng | 97,564 | +18,95 [14,94 đến 23,10] | 96,522 | +17,62 [11,58 đến 24,56] |

S hoán vị xác suất tên lớp sketch với từ dẫn đầu của sketch khi tên đã ở trong 32 từ đầu. P làm điều tương tự với tên lớp riêng của mỗi photo, kể cả ảnh sai. SP thực hiện cả hai. Các hàng mọi hạng bỏ điều kiện nằm trong 32. Không sửa ảnh thiếu tên một token. Mỗi lần đổi đều giữ nguyên dãy xác suất đã sắp xếp, độ tập trung và tổng xác suất. Không chọn theo AP.

X chỉ sửa sketch. Khi 32 từ đầu của photo chứa tên đích y, đổi chỗ y với từ dẫn đầu của sketch, bất kể y đứng hạng nào ở sketch. Áp dụng cả cho photo sai đề xuất y. X ngoài chỉ làm thế khi y nằm ngoài 32 từ đầu của sketch. Viết q và p cho hai phân bố và i cho từ dẫn đầu sketch, thay đổi điểm của cặp đủ điều kiện là (q[i] − q[y]) × (p[y] − p[i]). Hiệu có thể âm.

| Phân rã ở bốn bản | Δ Ext-1 | Δ Ext-2 |
|---|---:|---:|
| P trừ S | −0,44 [−0,73 đến −0,16] | −0,88 [−2,13 đến 0,73] |
| S trung bình hai thứ tự | +1,45 [1,05 đến 1,91] | +1,76 [1,07 đến 2,50] |
| P trung bình hai thứ tự | +1,01 [0,73 đến 1,32] | +0,88 [−0,30 đến 2,67] |
| Tương tác SP | −0,08 [−0,21 đến 0,03] | +0,48 [−0,14 đến 1,47] |
| X trừ S | +9,55 [6,91 đến 12,58] | +12,64 [7,59 đến 18,51] |
| X trừ X ngoài | +1,23 [0,87 đến 1,65] | +1,27 [0,77 đến 1,82] |

X ngoài đóng góp 88,9% / 91,0% của hiệu X so bốn bản. Sửa cả hai phía trong 32 cho 81,074 / 81,539. Tính toàn cấu hình này so với **P376 gốc** là +4,63 / +6,22. Ngay cả phép đổi cụ thể có đáp án này vẫn dưới +5 ở Ext-1. Không suy rộng thành giới hạn của mọi cách chọn từ.

## Lặp trên P376 gốc

| Can thiệp giả định | Ext-1 mAP@all | Δ so P376 gốc | Ext-2 mAP@200 | Δ so P376 gốc |
|---|---:|---:|---:|---:|
| Trước can thiệp | 76,442 | — | 75,322 | — |
| S · sketch | 77,936 | +1,49 [1,09 đến 1,94] | 76,691 | +1,37 [0,77 đến 2,06] |
| P · photo | 77,470 | +1,03 [0,73 đến 1,35] | 75,736 | +0,41 [−0,91 đến 1,95] |
| SP · cả hai | 78,888 | +2,45 [1,86 đến 3,09] | 77,556 | +2,23 [0,95 đến 3,87] |
| X · photo đề cử cho sketch | 89,140 | +12,70 [9,51 đến 16,35] | 92,435 | +17,11 [11,00 đến 23,88] |
| X ngoài · chỉ khi sketch bỏ sót | 87,906 | +11,46 [8,39 đến 15,00] | 91,256 | +15,93 [9,90 đến 22,74] |

| Phân rã trên ảnh gốc | Δ Ext-1 | Δ Ext-2 |
|---|---:|---:|
| P trừ S | −0,47 [−0,79 đến −0,16] | −0,96 [−2,13 đến 0,39] |
| S trung bình hai thứ tự | +1,46 [1,07 đến 1,88] | +1,59 [0,94 đến 2,32] |
| P trung bình hai thứ tự | +0,99 [0,72 đến 1,27] | +0,64 [−0,33 đến 2,01] |
| Tương tác SP | −0,08 [−0,19 đến 0,02] | +0,45 [−0,19 đến 1,52] |
| X trừ S | +11,20 [8,12 đến 14,75] | +15,74 [9,69 đến 22,55] |
| X trừ X ngoài | +1,23 [0,89 đến 1,61] | +1,18 [0,65 đến 1,75] |

Hiệu riêng S là trung bình của (S − gốc cùng nền) và (SP − P). Tính tương tự với P. Hiệu hai đóng góp đúng bằng P − S. Tương tác bằng SP trừ S trừ P cộng mốc tương ứng. Ngoặc vuông báo khoảng 95% bootstrap ghép lớp, 10.000 lần với seed 42. Đã dùng cả hai split để nghiên cứu.

## Vị trí tên lớp trước sửa

| Ảnh | Thiếu token | Hạng 1 | Hạng 2–32 | Sau 32 |
|---|---:|---:|---:|---:|
| Sketch gốc · Ext-1 | 1074 (7,6%) | 3671 (25,9%) | 5547 (39,1%) | 3887 (27,4%) |
| Sketch gốc · Ext-2 | 1630 (12,8%) | 1723 (13,6%) | 4890 (38,5%) | 4451 (35,1%) |
| Sketch bốn bản · Ext-1 | 1074 (7,6%) | 3649 (25,7%) | 5868 (41,4%) | 3588 (25,3%) |
| Sketch bốn bản · Ext-2 | 1630 (12,8%) | 1823 (14,4%) | 5277 (41,6%) | 3964 (31,2%) |
| Photo · Ext-1 | 1400 (8,2%) | 5688 (33,3%) | 7544 (44,1%) | 2468 (14,4%) |
| Photo · Ext-2 | 1724 (13,7%) | 3039 (24,2%) | 5260 (41,9%) | 2529 (20,1%) |

Trên 3.588 / 3.964 sketch có tên đơn nhưng ngoài 32 ở bốn bản, X ngoài giúp 3.542 / 3.807 và làm giảm AP ở 46 / 44. Các mức tăng +9,81 / +12,88 trong bảng dùng mẫu số toàn bộ 14.179 / 12.694 truy vấn. Chỉ việc biết tên chính xác quyết định từ nào được đổi. Không dùng nhãn thì [nâng theo FP](FP_ADMISSION_RESULTS.md) và [hỏi hai tên](PAIRED_NAMES_RESULTS.md) đều gặp lỗi chọn sai. Phép đo chưa cho thấy dấu hiệu nào đủ mạnh để phục hồi các trường hợp này. Để ưu tiên một cơ chế tiếp theo, cần kiểm tra trên tên bị bỏ sót **và** số ảnh sai được nâng theo, trước khi kết luận từ mức tăng giả định.

## Chỉ số bổ sung

| Điều kiện | Ext-1 P@100 / trắng % / hạng đầu TB | Ext-2 P@200 / trắng % / hạng đầu TB |
|---|---:|---:|
| Gốc · Trước can thiệp | 82,22 / 7,03 / 74,09 | 73,29 / 5,29 / 38,08 |
| Gốc · S · sketch | 83,36 / 6,84 / 72,86 | 74,50 / 5,14 / 37,10 |
| Gốc · P · photo | 82,20 / 7,61 / 81,33 | 73,90 / 5,77 / 41,96 |
| Gốc · SP · cả hai | 83,34 / 7,40 / 80,05 | 75,83 / 5,65 / 40,98 |
| Gốc · X · photo đề cử cho sketch | 97,77 / 0,28 / 2,75 | 89,98 / 0,47 / 5,02 |
| Gốc · X ngoài · chỉ khi sketch bỏ sót | 96,70 / 0,46 / 3,93 | 88,80 / 0,61 / 5,89 |
| Bốn bản · Trước can thiệp | 85,05 / 5,60 / 56,69 | 76,86 / 4,55 / 32,62 |
| Bốn bản · S · sketch | 86,10 / 5,40 / 55,66 | 78,20 / 4,38 / 31,36 |
| Bốn bản · P · photo | 85,06 / 6,12 / 62,92 | 77,58 / 5,03 / 36,19 |
| Bốn bản · SP · cả hai | 86,12 / 5,91 / 61,81 | 79,70 / 4,82 / 34,87 |
| Bốn bản · X · photo đề cử cho sketch | 98,21 / 0,20 / 2,20 | 90,65 / 0,36 / 4,12 |
| Bốn bản · X ngoài · chỉ khi sketch bỏ sót | 97,23 / 0,39 / 3,18 | 89,37 / 0,50 / 5,19 |
| Bốn bản · S · mọi hạng | 98,45 / 0,18 / 2,10 | 90,98 / 0,31 / 3,76 |
| Bốn bản · P · mọi hạng | 85,22 / 6,44 / 67,50 | 78,45 / 5,66 / 40,89 |
| Bốn bản · SP · mọi hạng | 99,28 / 0,12 / 1,74 | 95,63 / 0,41 / 3,76 |

Trắng là không có ảnh đúng trong 200 kết quả, hạng bắt đầu từ 1. Mỗi hàng đánh giá đủ 17.100 / 12.552 photo, kể cả bản trùng.

## Tái lập và kiểm tra

Từ cùng thư mục đầu ra và môi trường của [thí nghiệm đối chứng](MATCHED_BASELINES_RESULTS.md), chạy `python -u ../patchstudy/name_exchange.py > name_exchange.log`. Thực hiện qua training-free.ipynb trên A100-SXM4-40GB, tối đa 9 tiến trình đánh giá. Cố định ma trận điểm chưa có nhãn và các danh sách 32 ID mỗi ảnh bằng SHA-256 trước khi gọi phần đánh giá có nhãn. Khớp năm chỉ số trung bình của cả hai mốc đến 10⁻⁷. Kiểm tra cặp từ pixel tại hai mốc, thêm bớt, đảo, nhân bản ảnh và thay sketch khác, sai lệch dưới 1,61 × 10⁻⁶. Kiểm tra trực tiếp 800 cặp trên mỗi nền mỗi split bằng công thức hoán vị và thứ tự lô khác, lệch dưới 10⁻¹². Phát lại cả 15 hàng qua evaluator KD-SBIR. Sai lệch tối đa AP và precision theo truy vấn dưới 0,000023 điểm. Không mở TU-Berlin. Không có tham số nào được học từ nhãn.

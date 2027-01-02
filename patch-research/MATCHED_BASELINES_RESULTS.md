# Tô và lật sketch giúp FP và P376 bao nhiêu khi giữ nguyên phương pháp gốc?

[Thiết kế c0ead15c](MATCHED_BASELINES_PROTOCOL.md) · [Tạo đầu vào ecfefca1](patchstudy/matched_encode.py) · [Chấm điểm 3546841e](patchstudy/matched_grade.py) · [Ext-1](patchstudy/matched_grade_1.json) · [Ext-2](patchstudy/matched_grade_2.json)

**Bốn bản tăng 1,61 / 3,15 điểm mAP trên FP và 2,18 / 3,58 điểm trên P376.** Mỗi mức tăng lấy chính mô hình gốc của nhánh làm đối chứng. Phần đọc chéo sau bốn bản chỉ thêm 0,25 / 0,15 điểm trên P376. Khoảng tin cậy của cả hai phần tăng nhỏ này đều chứa 0. Dừng phát triển phép đọc chéo theo cách này. Giữ bốn bản làm đối chứng nếu một phương pháp sau dùng cùng các đầu vào đó.

## Thiết kế

Dùng chính các pixel của bốn bản cho cả hai nhánh, gồm gốc, lật ngang, tô xám và tô xám lật ngang. Chỉ nhân mức trắng ở pixel trắng hoàn toàn với 1 − a/2, với a là mức bao kín liên tục đã định trong [thí nghiệm về vùng hở](OPEN_DISTANCE_RESULTS.md). [Giữ khoảng rỗng bằng quy tắc chẵn lẻ](FP_FILL_AUDIT_RESULTS.md) là phép khác. Hàng chỉ bản tô thay toàn bộ ảnh gốc bằng bản tô. Các hàng nhiều bản lấy trung bình đều điểm từng cặp, giữ nguyên photo. Cùng OpenAI CLIP ViT-B/32 đóng băng. FP chấm bằng cosine của thông điệp attention. P376 dùng Q và B với từ điển CLIP cố định 32.875 từ và hệ số 90.

Ext-1 có 14.179 sketch, 17.100 photo và 25 lớp. Ext-2 có 12.694 sketch, 12.552 photo và 21 lớp. Giữ bản trùng. Tính chênh từ điểm chưa làm tròn. Ngoặc vuông là khoảng tin cậy 95% bootstrap ghép cặp theo lớp, 10.000 lần, seed 42. Cùng cách phá hòa cho mọi hàng. Tất cả mAP và P@K dùng thang 0–100.

## FP, mọi hàng trừ FP gốc

| Đầu vào | Ext-1 mAP@all | Δ so FP | Ext-2 mAP@200 | Δ so FP |
|---|---:|---:|---:|---:|
| FP gốc | 69,159 | — | 64,692 | — |
| Chỉ bản tô | 68,960 | −0,20 [−2,15 đến 1,97] | 66,851 | +2,16 [−1,31 đến 5,65] |
| Gốc + lật | 69,765 | +0,61 [0,44 đến 0,80] | 65,389 | +0,70 [0,50 đến 0,91] |
| Gốc + tô | 70,349 | +1,19 [0,16 đến 2,37] | 67,346 | +2,65 [0,81 đến 4,58] |
| Bốn bản | 70,768 | +1,61 [0,60 đến 2,80] | 67,840 | +3,15 [1,30 đến 5,09] |

## P376, mọi hàng trừ P376 gốc

| Đầu vào và cách chấm | Ext-1 mAP@all | Δ so P376 | Ext-2 mAP@200 | Δ so P376 |
|---|---:|---:|---:|---:|
| P376 gốc | 76,442 | — | 75,322 | — |
| Chỉ bản tô | 75,720 | −0,72 [−2,93 đến 1,86] | 76,887 | +1,56 [−1,28 đến 4,55] |
| Gốc + lật | 77,370 | +0,93 [0,76 đến 1,11] | 76,254 | +0,93 [0,63 đến 1,24] |
| Gốc + tô | 77,861 | +1,42 [0,37 đến 2,76] | 78,098 | +2,78 [1,17 đến 4,51] |
| Bốn bản | 78,619 | +2,18 [1,12 đến 3,53] | 78,900 | +3,58 [1,85 đến 5,44] |
| Bốn bản, bù đều | 77,255 | +0,81 [−0,39 đến 2,10] | 79,252 | +3,93 [2,00 đến 5,92] |
| Bốn bản, đọc chéo E+A | 78,867 | +2,42 [1,45 đến 3,63] | 79,050 | +3,73 [1,94 đến 5,61] |

Bù đều giữ 16 từ có xác suất photo lớn nhất với giá trị fp16 rồi chia đều phần còn lại. [Đọc chéo E+A](HIDDEN_WORDS_RESULTS.md) dùng thêm xác suất photo thực tại 16 từ đứng đầu của sketch chưa có trong 16 từ của photo. Cách này cần truy cập thêm dữ liệu photo. Nó khác phép ước lượng từ 64 byte. Bù đều có điểm Ext-2 cao hơn đọc chéo nhưng thấp hơn trên Ext-1. Chọn hàng riêng cho từng split sẽ vi phạm yêu cầu dùng một cấu hình.

## Đo riêng từng bước

Tính đóng góp của tô bằng trung bình hai hiệu (gốc + tô) trừ gốc và bốn bản trừ (gốc + lật). Tính tương tự cho lật. Hai đóng góp này cộng lại bằng lợi ích của bốn bản. Tương tác bằng điểm bốn bản cộng điểm gốc rồi trừ điểm của hai cặp. Khi số này âm, hiệu quả của việc thêm can thiệp thứ hai giảm so với thêm nó trước.

| Thay đổi trong cùng nhánh | Δ Ext-1 | Δ Ext-2 |
|---|---:|---:|
| FP · Thêm lật sau khi đã có bản tô | +0,42 [0,29 đến 0,55] | +0,49 [0,34 đến 0,64] |
| FP · Thêm tô sau khi đã có bản lật | +1,00 [−0,02 đến 2,18] | +2,45 [0,61 đến 4,35] |
| FP · Đóng góp của tô, trung bình hai thứ tự | +1,10 [0,08 đến 2,27] | +2,55 [0,71 đến 4,46] |
| FP · Đóng góp của lật, trung bình hai thứ tự | +0,51 [0,37 đến 0,67] | +0,60 [0,43 đến 0,77] |
| FP · Tương tác giữa tô và lật | −0,19 [−0,28 đến −0,11] | −0,20 [−0,33 đến −0,10] |
| P376 · Thêm lật sau khi đã có bản tô | +0,76 [0,62 đến 0,90] | +0,80 [0,52 đến 1,07] |
| P376 · Thêm tô sau khi đã có bản lật | +1,25 [0,21 đến 2,57] | +2,65 [1,01 đến 4,46] |
| P376 · Đóng góp của tô, trung bình hai thứ tự | +1,33 [0,29 đến 2,66] | +2,71 [1,10 đến 4,49] |
| P376 · Đóng góp của lật, trung bình hai thứ tự | +0,84 [0,69 đến 1,00] | +0,87 [0,60 đến 1,13] |
| P376 · Tương tác giữa tô và lật | −0,17 [−0,26 đến −0,09] | −0,13 [−0,32 đến 0,11] |
| P376 · Đọc chéo trừ bốn bản đủ từ | +0,25 [−0,03 đến 0,53] | +0,15 [−0,04 đến 0,35] |
| P376 · Đọc chéo trừ bù đều | +1,61 [1,00 đến 2,34] | −0,20 [−0,39 đến −0,02] |

Phần đọc chéo phụ thuộc mạnh vào đối chứng. So với bù đều, nó giúp trên Ext-1 và giảm trên Ext-2. So với bốn bản đầy đủ, cả hai ước lượng đều nhỏ. Việc bốn bản cải thiện mAP không đủ để kết luận tô riêng cải thiện mọi sketch, hoặc để xem lấy trung bình nhiều bản là đóng góp mới.

## Truy vấn nào được lợi?

Mỗi hàng so bốn bản với gốc cùng nhánh. Phần tăng và phần mất là tổng riêng các hiệu AP dương và âm chia cho **toàn bộ** số sketch. Số truy vấn ở hai cột cuối là số tuyệt đối. Trắng nghĩa là không có photo đúng trong 200 kết quả đầu.

| Nhánh | Lớp tăng mAP | Phần tăng | Phần mất | AP tăng ≥5 / giảm ≥5 | Hết trắng / mới trắng |
|---|---:|---:|---:|---:|---:|
| FP · Ext-1 | 17/25 | +3,64 | −2,03 | 2615 / 1606 | 157 / 61 |
| FP · Ext-2 | 14/21 | +5,45 | −2,30 | 3197 / 1704 | 141 / 62 |
| P376 · Ext-1 | 22/25 | +3,70 | −1,52 | 2184 / 1166 | 334 / 131 |
| P376 · Ext-2 | 19/21 | +5,80 | −2,22 | 2349 / 1106 | 258 / 165 |

Ngay cả khi dùng nhãn để giữ toàn bộ phần tăng và xóa toàn bộ phần mất của đúng hai lựa chọn gốc hoặc bốn bản, Ext-1 chỉ có thể tăng 3,64 điểm trên FP và 3,70 điểm trên P376. Đây là giới hạn cho quy tắc chọn giữa hai bảng xếp hạng nguyên vẹn này. Nó chưa giới hạn các phép đối sánh mới.

| Cấu hình | Ext-1 P@100 / trắng % / hạng đúng đầu TB | Ext-2 P@200 / trắng % / hạng đúng đầu TB |
|---|---:|---:|
| FP · gốc | 76,85 / 3,51 / 38,05 | 61,53 / 2,60 / 21,01 |
| FP · Chỉ bản tô | 77,23 / 3,15 / 30,49 | 63,40 / 2,69 / 22,01 |
| FP · Gốc + lật | 77,54 / 3,27 / 35,40 | 62,16 / 2,22 / 19,10 |
| FP · Gốc + tô | 78,48 / 3,03 / 30,33 | 63,92 / 2,18 / 18,19 |
| FP · Bốn bản | 78,98 / 2,84 / 28,77 | 64,40 / 1,98 / 16,93 |
| P376 · gốc | 82,22 / 7,03 / 74,09 | 73,29 / 5,29 / 38,08 |
| P376 · Chỉ bản tô | 82,02 / 6,20 / 58,58 | 74,81 / 5,48 / 39,61 |
| P376 · Gốc + lật | 83,32 / 6,74 / 69,96 | 74,28 / 4,84 / 36,11 |
| P376 · Gốc + tô | 84,11 / 5,92 / 59,32 | 76,07 / 4,88 / 34,87 |
| P376 · Bốn bản | 85,05 / 5,60 / 56,69 | 76,86 / 4,55 / 32,62 |
| P376 · Bốn bản, bù đều | 85,30 / 5,53 / 52,60 | 77,11 / 4,43 / 31,36 |
| P376 · Bốn bản, đọc chéo E+A | 85,17 / 5,54 / 54,63 | 77,02 / 4,44 / 31,90 |

## Kiểm chứng và giới hạn

- Chạy trong `training-free.ipynb`, NVIDIA A100-SXM4-40GB. Từ môi trường và đầu vào của [lần chấm trước](HIDDEN_WORDS_RESULTS.md), đặt `PYTHONPATH` trỏ tới `ab_src`, chạy `python -u ../patchstudy/matched_encode.py > matched_encode.log` rồi `python -u ../patchstudy/matched_grade.py > matched_grade.log` trong thư mục `out`. Dùng 10 worker đọc sketch, tối đa 9 tiến trình chạy evaluator KD-SBIR. [Mã băm Ext-1](patchstudy/matched_encode_1.json) và [Ext-2](patchstudy/matched_encode_2.json) khớp với các tệp đầu vào đã kiểm tra. Chỉ lưu kết quả tổng hợp trên Git.
- Dựng lại từ pixel 12 cặp mỗi split ở cả 12 cấu hình, thay đổi các sketch khác, thêm, bớt, lặp và đảo thứ tự photo, gồm cả ảnh có điểm cao. Sai số tuyệt đối lớn nhất 1,61 × 10⁻⁶ và 1,38 × 10⁻⁶ khi làm tròn lên. Ngưỡng đã khóa 2 × 10⁻⁴.
- Phát lại thứ hạng qua KD-SBIR trên mọi truy vấn và cấu hình, sai số tối đa dưới 0,000026 điểm cho AP và precision từng sketch. Sai khác mAP giữa các hàng lặp lại từ lần chấm trước cũng dưới 0,000026 điểm. Ext-2 chia tổng precision ở các vị trí đúng trong top 200 cho số lần đúng trong top 200, cho 0 nếu không có lần đúng nào.
- Với mức tăng 5 điểm trên từng nhánh, FP cần khoảng 74,159 / 69,692 và P376 cần khoảng 81,442 / 80,322. Chưa hàng nào đạt trên cả hai split. Hai split đã dùng để nghiên cứu. Khoảng tin cậy mô tả biến động theo lớp trong phép so sánh này, chưa hiệu chỉnh cho các lần thử trước. Chưa kiểm tra chuyển giao và không dùng TU-Berlin để chọn phương pháp.

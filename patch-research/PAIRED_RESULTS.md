# So sánh hai cách đọc tại các hạng gần nhau

[Giao thức](PAIRED_TEST.md) · [Mã](patchstudy/pair_contrast.py) · [Ext-1](patchstudy/pair_contrast_1.json) · [Ext-2](patchstudy/pair_contrast_2.json)

**Không dùng chênh lệch giữa hai đầu ra làm biểu diễn chính.** So hai vector CLS trừ FP trên sketch và photo chỉ đạt 51,75 / 54,05 mAP. Đối chứng đơn giản nhất giải quyết nhiều cặp khó nhất trong số các cách đọc đã xét là FP trừ trung bình gallery và chuẩn hóa lại ở cả hai phía.

| Cách đọc sketch và photo | mAP Ext-1 / Ext-2 | Chọn đúng hạng 1–200 (%) | Chọn đúng hạng 201–1000 (%) |
|---|---:|---:|---:|
| FP và FP | 69,16 / 64,69 | 49,63 / 49,91 | 50,28 / 50,14 |
| CLS và CLS | 30,16 / 36,18 | 41,85 / 49,61 | 41,50 / 47,30 |
| FP và CLS | 64,59 / 63,27 | 53,15 / 52,69 | 58,65 / 55,48 |
| CLS và FP | 49,23 / 54,13 | 46,54 / 49,45 | 37,43 / 45,32 |
| CLS trừ FP, cả hai phía | 51,75 / 54,05 | 42,54 / 48,95 | 43,77 / 46,91 |
| FP trừ trung bình gallery, chuẩn hóa lại | 70,82 / 65,94 | 61,93 / 61,82 | 64,34 / 65,43 |

Xét cặp kề nhau theo thứ tự gốc của FP. Chỉ giữ cặp có đúng một photo phù hợp khi chấm, tính tỷ lệ trong từng sketch rồi lấy trung bình. Nhóm đầu có 8.437 / 10.694 sketch đủ điều kiện, nhóm sau có 14.032 / 12.658. Chênh lệch so với FP của dòng cuối là +12,30 [5,88, 18,61] / +11,91 [3,91, 19,88] ở vùng đầu và +14,07 [7,75, 20,53] / +15,29 [7,18, 23,14] ở vùng sau. Với FP và CLS, chỉ vùng sau có hai cận dưới dương. Khoảng 95% lấy bootstrap ghép theo lớp, chưa hiệu chỉnh nhiều phép so.

Các cặp được xác định bằng FP nên tỷ lệ ở đây chỉ đo khả năng quyết định lại một cặp sát nhau. Lợi thế có thể mất khi hoán đổi các ảnh cách xa nhau. Hạng 201–1000 không trực tiếp tính vào AP@200 khi xếp bằng FP. Thí nghiệm tiếp theo cần kiểm tra thông tin của từng ứng viên ngoài thứ hạng FP ở quy mô toàn gallery.

Tái lập trên A100-SXM4-40GB, training-free.ipynb, research/paired-readout-contrast. Từ [các bước tạo photo, token và CLS](CONDITIONAL_RESULTS.md), chỉ cần gallery_fp, ce_tokens, ce_native. Giao thức 1b50297f, mã 65532f34. Dùng python -Bu "$code/pair_contrast.py" trong cùng thư mục làm việc, với biến môi trường như trước. Xếp hạng ổn định trên GPU theo lô độc lập 256 sketch, seed 42. Hai split đã được dùng để phát triển. Đây là chẩn đoán trước bước đối chiếu KD-SBIR.

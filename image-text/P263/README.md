# P263 · Đối chứng cho cực đại qua 32 cột

P261 cho 89,73 trên 840 truy vấn Ext-2 khi biết đáp án. Một giải thích khác là chỉ cần 32 lần thử và 21 lớp. Giữ cùng 32.875 tọa độ, cùng số lần thử và phân phối tần suất theo thứ hạng trong danh sách của mỗi sketch, nhưng gán lại danh tính từ bằng một hoán vị ngẫu nhiên cố định seed 42 không phụ thuộc nhãn. Đây là đối chứng mất nội dung, chưa khớp phân phối mức độ quen thuộc từ. Chỉ evaluator tính cực đại hậu nghiệm. Đo chênh AP ghép lớp và số trường hợp AP ≥ 50 cùng P ≥ 25 giữa P261 và P263 cho toàn tập pilot và nhóm khó. Bác bỏ diễn giải 32 từ mang thông tin riêng cho sketch nếu cận dưới CI của chênh không dương. Không dùng để truy hồi. Cùng seed, chỉ mục, mẫu và RGB.

## Kết quả trên mẫu phát triển

40 sketch mỗi lớp. Ext-1 dùng mAP toàn tập và P@100. Ext-2 dùng mAP@200 và P@200. Bootstrap 10.000 lượt theo lớp. Các dòng best chọn bằng nhãn sau truy hồi và chỉ là cận chẩn đoán.

| Split | Đọc | mAP | Δ | CI 95% |
|---|---|---:|---:|---:|
| 1 | Route | 76.633 | +0.000 | [+0.000, +0.000] |
| 1 | no1 | 76.633 | -0.000 | [-0.000, +0.000] |
| 1 | no2 | 76.633 | -0.000 | [-0.000, +0.000] |
| 1 | no10 | 76.633 | -0.000 | [-0.000, +0.000] |
| 1 | word1 | 4.948 | -71.685 | [-76.539, -66.234] |
| 1 | best10 | 15.592 | -61.041 | [-66.944, -54.638] |
| 1 | best32 | 28.111 | -48.522 | [-55.629, -41.230] |
| 2 | Route | 72.941 | +0.000 | [+0.000, +0.000] |
| 2 | no1 | 72.942 | +0.000 | [-0.000, +0.001] |
| 2 | no2 | 72.942 | +0.000 | [-0.000, +0.001] |
| 2 | no10 | 72.942 | +0.000 | [-0.000, +0.001] |
| 2 | word1 | 5.617 | -67.324 | [-74.517, -59.469] |
| 2 | best10 | 29.486 | -43.456 | [-51.474, -34.507] |
| 2 | best32 | 51.329 | -21.613 | [-29.890, -12.924] |

Bảng chi tiết gồm [class_ap.csv](class_ap.csv), [runtime.csv](runtime.csv), [scores.csv](scores.csv).

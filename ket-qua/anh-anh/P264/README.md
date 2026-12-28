# P264 · Đối chứng đổi lớp trong bộ chấm

Giữ nguyên các từ, thứ hạng và điểm P261. Chỉ evaluator xác định AP của từng cột cho từng lớp khác sau nhận kết quả. Cận chọn đúng một từ được tính lại cho mỗi lớp. So sánh với trung bình mọi lớp khác và phân phối thu được khi hoán vị lớp ghép cặp. Dự đoán 32 từ chứa thông tin đặc thù nếu chênh AP so với đổi lớp có CI ghép lớp dương, kể cả với nhóm khó. Không dùng nhãn khi chọn từ. So thêm chênh lệch precision, độ tập trung theo lớp và thay thứ tự cột từ để kiểm tra cơ hội. Pilot 40 mỗi lớp như P261. Không dùng cận chọn theo đáp án làm điểm phương pháp.

## Kết quả trên mẫu phát triển

40 sketch mỗi lớp. Ext-1 dùng mAP toàn tập và P@100. Ext-2 dùng mAP@200 và P@200. Bootstrap 10.000 lượt theo lớp. Các dòng best chọn bằng nhãn sau truy hồi và chỉ là cận chẩn đoán.

| Split | Đọc | mAP | Δ | CI 95% |
|---|---|---:|---:|---:|
| 1 | Route | 76.633 | +0.000 | [+0.000, +0.000] |
| 1 | no1 | 74.389 | -2.244 | [-3.932, -0.864] |
| 1 | no2 | 75.837 | -0.797 | [-1.373, -0.309] |
| 1 | no10 | 76.439 | -0.194 | [-0.467, -0.009] |
| 1 | word1 | 59.596 | -17.038 | [-20.727, -13.567] |
| 1 | best10 | 78.973 | +2.340 | [+0.280, +4.623] |
| 1 | best32 | 85.484 | +8.851 | [+6.172, +12.384] |
| 2 | Route | 72.941 | +0.000 | [+0.000, +0.000] |
| 2 | no1 | 71.613 | -1.328 | [-3.143, +0.025] |
| 2 | no2 | 72.737 | -0.205 | [-0.911, +0.508] |
| 2 | no10 | 72.933 | -0.008 | [-0.183, +0.186] |
| 2 | word1 | 57.557 | -15.384 | [-18.930, -11.786] |
| 2 | best10 | 80.386 | +7.444 | [+4.070, +11.044] |
| 2 | best32 | 89.727 | +16.786 | [+12.246, +21.519] |

Bảng chi tiết gồm [class_ap.csv](class_ap.csv), [corroboration.csv](corroboration.csv), [null.csv](null.csv), [runtime.csv](runtime.csv), [scores.csv](scores.csv), [selection.csv](selection.csv), [specificity.csv](specificity.csv).

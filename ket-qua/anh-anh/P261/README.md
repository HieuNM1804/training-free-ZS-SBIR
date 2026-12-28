# P261 · Từ đúng nghĩa hay từ có sức truy hồi

Đăng ký 27/12, trước chạy. Ở P249 nhóm dưới 20 làm mất 10,37 và 16,16 điểm, đổi photo giữa 7 cách đã đo chỉ có thể lấy lại 0,29 và 1,38. Giả thuyết là có từ có ích xa hạng đầu nhưng bị áp đảo. Trái lại, nếu ngay cả từ tốt nhất trong 32 từ không đủ thì cần tìm tín hiệu mới ở encoder. Cố định Route, 32.875, β90. Chấm độc lập từng cột của phân phối photo được chỉ ra bởi 32 logit đầu ở sketch. Chỉ evaluator xem lớp và lấy cực đại AP sau khi đã xếp hạng. Đo tác động xóa từ đầu phía sketch giữ chuẩn hóa, cùng đối chứng xóa từ thứ 2 và 10. Giữ toàn bộ photo và cách chấm. So với cận 1, 2, 5, 10, 32, báo AP thô và điểm chính thức cùng số ảnh đúng. Đây là chẩn đoán trên 40 sketch mỗi lớp. Nếu cận top 10 không tới 80 ở một split thì loại luôn cơ chế chọn một trong 10. Không chọn tham số bằng nhãn. Không tiếp tục nếu nghi ngờ do hòa điểm.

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

Bảng chi tiết gồm [class_ap.csv](class_ap.csv), [direct.csv](direct.csv), [fallback.csv](fallback.csv), [persistence.csv](persistence.csv), [runtime.csv](runtime.csv), [scores.csv](scores.csv), [transfer.csv](transfer.csv), [winner.csv](winner.csv).

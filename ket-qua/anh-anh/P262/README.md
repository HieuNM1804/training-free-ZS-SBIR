# P262 · Kiểm định nhân quả cho lưới patch

27/12, hậu P260 Ext‑2. Chia pha tăng 1,52 điểm trên mẫu nhưng CI gồm 0. Tách khả năng đây chỉ là giảm bậc đồ thị. So các đồ thị giữ nguyên số key, khối lượng tự đọc, số patch và một CLS. Đồ thị A là cùng pha của SeeFine, B chọn ngẫu nhiên không hoàn lại đúng số ô không chồng với ô truy vấn, giữ tự đọc. Đồ thị C là các nhóm cùng kích thước với A nhưng hoán vị ngẫu nhiên, D là các nhóm hoán vị hàng theo pha cột, vẫn không chung pixel trong nhóm nhưng không cùng pha. E giữ A nhưng thay embedding dày bằng nội suy. Dự đoán nếu cấu trúc tọa độ tương đối quan trọng thì A thắng B, C và D. Nếu D ngang hoặc hơn và thắng B thì chính các nhóm rời nhau bền qua tầng có ích. Không coi các chênh lệch giữa đối chứng là method. Tất cả so với Route, β90 32.875 như P260. Không thay stride. Đo 40 sketch/lớp cùng hạt 42. Kiểm tra CI ghép lớp, ngưỡng loại +1,5 và +2 cho Ext‑1 áp dụng khi cân nhắc ứng viên.

Trước khi chạy, kiểm tra lại đồ thị D cho số phần tử 49, 42, 39, 39 so với A có 49, 42, 42, 36. D kiểm tra độ bền khi lưới lệch, chỉ B khớp từng bậc và C khớp toàn phân bố bậc. Không suy tác động riêng của hình học từ D.

## Kết quả trên mẫu phát triển

40 sketch mỗi lớp. Ext-1 dùng mAP toàn tập và P@100. Ext-2 dùng mAP@200 và P@200. Bootstrap 10.000 lượt theo lớp. Các dòng best chọn bằng nhãn sau truy hồi và chỉ là cận chẩn đoán.

| Split | Đọc | mAP | Δ | CI 95% |
|---|---|---:|---:|---:|
| 1 | CLIP | 30.605 | -46.028 | [-51.417, -40.719] |
| 1 | Route | 76.633 | +0.000 | [+0.000, +0.000] |
| 1 | phase | 77.087 | +0.454 | [-0.774, +1.637] |
| 1 | sparse | 63.377 | -13.257 | [-16.896, -9.858] |
| 1 | random | 62.001 | -14.632 | [-19.307, -10.257] |
| 1 | stagger | 75.882 | -0.751 | [-2.473, +0.895] |
| 1 | interpolated | 73.425 | -3.208 | [-5.368, -1.325] |
| 2 | CLIP | 34.949 | -37.993 | [-45.968, -29.284] |
| 2 | Route | 72.941 | +0.000 | [+0.000, +0.000] |
| 2 | phase | 74.459 | +1.518 | [-0.358, +3.445] |
| 2 | sparse | 63.012 | -9.930 | [-14.444, -5.328] |
| 2 | random | 62.751 | -10.190 | [-15.910, -4.452] |
| 2 | stagger | 73.626 | +0.685 | [-1.591, +2.952] |
| 2 | interpolated | 71.016 | -1.926 | [-6.022, +2.174] |

Bảng chi tiết gồm [class_ap.csv](class_ap.csv), [pairs.csv](pairs.csv), [runtime.csv](runtime.csv), [scores.csv](scores.csv).

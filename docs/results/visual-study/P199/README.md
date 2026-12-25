# P199 · Thông tin từ text encoder giúp FP nhưng chưa có lợi thế riêng cho head

**Loại trên Ext‑1.** 14.179 sketch, 17.100 photo giữ nguyên, hai T4 trên Kaggle offline. [Khóa](plan.md) · [Phép tính và tiền lệ](sources.md) · [Điểm](metrics.csv) · [Đối chứng](paired.json) · [Quyết định](decision.json).

Balance 70,177 @all và 78,339 @200. CLIP 30,161 và 42,341. FP 69,159 và 77,421. Psham 70,353 và 78,495. Balance tăng 1,018 [0,155, 1,920] so FP, tăng 19 lớp. Sửa 2.445.640.232 cặp, hỏng 1.842.661.204. Top 200 có 289.763 lượt dương vào, 260.756 ra. So Psham giảm 0,175 [−1,337, 0,991], sửa 2.511.518.856, hỏng 2.423.545.993, vào 463.937 và ra 465.942. CI95 ghép theo lớp, seed 42, 10.000 lượt.

Tăng 1,462 so tráo tọa độ chữ, 1,027 so bỏ chữ, chỉ 0,023 [−0,658, 0,672] so hai projector. IsoFP đạt 70,051. Chưa tách được lợi ích từ từng head. Chỉ biến đổi photo đạt 70,508, hơn Psham 0,155 [−0,734, 1,026], tăng 11/25 lớp. Không chọn lại ablation.

Với q và p đã chuẩn hóa và G đối xứng, hai ablation một phía cùng tử qᵀGp. Chỉ sửa sketch chia cho ‖Gq‖ cố định theo query. Chỉ sửa photo chia cho ‖Gp‖ theo ứng viên. Trong số học chính xác, mọi khác biệt thứ tự giữa hai phía chỉ do mẫu số. Chênh +0,277 [−0,428, 1,051] chưa chứng minh ưu thế theo miền.

Đã khớp 142 đoạn và 5 mốc. Khi đảo gallery, 20 sai khác số học cỡ 2,23e−16, không đổi vị trí top 100, 200, 512 ở ca kiểm tra. Chỉ chẩn đoán. Dùng launch.py, smoke.py, launch.py --start, pull.py --watch, finish.py.

## Hậu kiểm sau khi biết điểm riêng từng phía

Mức tăng của hai lần thay riêng cộng lại cao hơn mức tăng khi thay đồng thời 1,402 [0,923, 1,898] điểm mAP@all, cùng dấu ở 22/25 lớp. Phần tính ở hạng trên 1000 của mỗi thứ tự là 1,178 [0,765, 1,606]. Đây là phần đóng góp theo hạng riêng trong mỗi cấu hình. Chưa kết luận hai lần sửa tác động cùng bộ ba. [Thiết kế](normalization.md) và [kết quả](normalization.json). Chạy normalization.py với dữ liệu P199. Cả hai phép biến đổi một phía dùng chung dạng song tuyến tính. Do đó không suy ra lỗi photo nặng hơn lỗi sketch.

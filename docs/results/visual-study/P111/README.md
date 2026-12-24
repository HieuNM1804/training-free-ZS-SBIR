# P111 · Hướng cố định nào có thể giải thích tác động của CLS?

**Loại giả thuyết về bias cộng.** Với một sketch, bỏ thành phần theo hướng cộng affine của 11 block hầu như không cải thiện FP. Khi giữ cùng độ dịch góc, chưa tách được lợi ích của hướng CLS riêng từng ảnh so với hướng từ CLS chạy một mình. [Kế hoạch](plan.md) · Tiền lệ (tệp cục bộ) · [Tiêu chí](gates.json).

| Sketch so với photo FP | mAP toàn bảng / @200 | Δ so FP [CI95] | Cặp sửa / hỏng | Đúng vào / ra 200 |
|---|---:|---:|---:|---:|
| FP | 69,159 / 77,421 | mốc | | |
| QA bỏ hướng affine | 69,156 / 77,410 | −0,003 [−0,054 · 0,037] | 88.238.197 / 104.439.765 | 15.538 / 15.811 |
| Solo bỏ hướng CLS đơn | 69,805 / 77,998 | +0,646 [0,264 · 1,052] | 734.472.579 / 456.505.444 | 80.344 / 61.988 |
| AngleS theo Solo ở góc của Qproj | 70,105 / 78,381 | +0,946 [0,212 · 1,701] | 1.233.119.179 / 941.553.435 | 174.425 / 144.746 |
| Qproj bỏ hướng CLS của sketch | 70,186 / 78,325 | +1,027 [0,452 · 1,668] | 1.033.721.784 / 719.030.345 | 153.069 / 125.305 |

CLIP gốc đạt 30,161 / 42,341. Qproj cao hơn CLIP 40,025 [35,357 · 44,930]. Hầu hết mức tăng đã có ở FP. So Qproj, QA giảm 1,029 [−1,672 · −0,448]. Ở cùng góc, hướng affine kém hướng dư 0,328 [−0,980 · 0,280] và kém đối chứng quay 0,031 [−0,631 · 0,485]. Hai dự đoán chính đều trượt. Không chỉnh hệ số.

## Kiểm tra sau chạy

Đổi hướng chiếu từ CLS thật sang hướng CLS chạy một mình làm giảm 0,380 [0,113 · 0,664]. Khi giữ góc của CLS thật, chênh lệch Qproj − AngleS chỉ còn 0,080 [−0,179 · 0,354], tăng ở 14/25 lớp. Chênh lệch tuyệt đối trung bình từng sketch 0,806 [0,676 · 0,960], có 8.215 tăng và 5.964 giảm. Không có bằng chứng tương đương. AngleS vẫn dùng CLS từng sketch để xác định góc và dấu tiếp tuyến theo FP. Ví dụ gần trung vị mỗi nhóm, Bell 8585-3 tăng AP 67,514 → 67,891, Snail 11540-1 giảm 94,922 → 94,599 khi chuyển AngleS sang Qproj. Số ảnh đúng ở 200 vị trí đầu giữ nguyên ở cả hai. Chênh từng cặp (tệp cục bộ).

Với hướng affine, chuẩn hóa riêng từng photo thay đổi mAP +0,000013 [−0,01378 · 0,01711]. Đối chứng PA và BothA phải đồng hạng trong số học thực. Thực tế 2.872 sketch đổi AP ở mức rất nhỏ, không đổi thành viên đúng trong 200. Không khái quát kết quả này sang mọi hướng. Qproj tăng độ tách trung bình đã chia cho độ lệch chuẩn điểm +0,05382 [0,03251 · 0,07674]. Biên cosine thô thay đổi −0,00247 [−0,00533 · 0,00046]. Chỉ tính sau chấm. Tách chuẩn hóa (tệp cục bộ) · Hiệu ứng (tệp cục bộ).

## Tái lập

Mã 1f6c77bc, nhánh research/visual-cls-origin. Chạy launch.py --start rồi pull.py --watch, finish.py, identity.py và angle_control.py từ gốc như P110. Gói khóa (tệp cục bộ). 14.179 sketch × 17.100 photo, 2 T4 offline, 25 lớp Ext-1 đã dùng để phát triển. Bootstrap ghép 10.000 seed 42. Dựng chỉ mục và khởi động 52,7–57,9 giây, bộ nhớ đỉnh 1,149 GB, trung vị 22,4–22,6 ms cho worker 16 cấu hình. Cấu hình Both ở probe 3-0 tráo hai vị trí ngoài 200 do hòa. Điểm theo ID khớp. [Kiểm tra](validation.json) · [Từng lớp](classes.csv) · [Mọi cấu hình](metrics.csv) · [So từng cặp](paired.json) · Cùng bộ ba (tệp cục bộ). Không chạy Ext-2 hay TU.

## Phản chứng về độ phân tán, bổ sung sau khi xem kết quả

Trong 14.179 sketch so FP, Qproj và AngleS cùng tăng ở 7.256, cùng giảm ở 4.311, đổi dấu ở 2.612 (18,42%, CI95 theo lớp [13,79 · 23,13]). Qproj tăng riêng 1.789, AngleS tăng riêng 823. Cả hai đều có thể làm hỏng nhiều truy vấn.

Gọi M là điểm trung bình ảnh đúng trừ ảnh sai và S là độ lệch chuẩn toàn bộ điểm của một truy vấn. Phân rã chính xác Δ(M/S) thành trung bình của nghịch đảo S nhân ΔM và trung bình M nhân Δ(1/S). Qproj làm S giảm trung bình 2,881% và thay đổi hai phần lần lượt −0,01768 và +0,07150. Sham làm S giảm 3,108%, nhưng hai phần là −0,10454 và +0,08705. Chỉ thu hẹp phân tán không đủ. Mọi phép nhân dương toàn bộ điểm của cùng một truy vấn đều giữ hạng trong số học thực. Không suy ra chiều nhân quả từ hai moment, không dùng thống kê gallery khi chấm. Số liệu (tệp cục bộ) và mã cancellation.py trong b53cc3d9.

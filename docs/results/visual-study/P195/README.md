# P195 · Nhận ra ảnh nguồn chưa đủ để tìm những ảnh còn lại cùng lớp

[Đã khôi phục 379 truy vấn và đối chiếu toàn bộ Ext‑1](../P195-replay/README.md). Bản tạm bên dưới được giữ để kiểm tra lịch sử.

**Kết quả tạm trên 13.800/14.179 sketch của Ext‑1.** Bridge mất kết nối trước khi lấy 379 truy vấn cuối của một lớp. Đã kiểm 138 đoạn, khớp ID và AP năm đối chứng với P194. Chưa có hai tệp chấm đầy đủ. Chỉ dùng để bác hướng trực tiếp. Xem [kế hoạch](plan.md), [nguồn](sources.md), [đo trên phần đủ](partial_bands.json), [cận](triage.json), [cặp đảo](result.json).

U9 giữ quan hệ từng cặp patch sau khi loại xu hướng riêng từng patch. mAP@all trên cùng phần đã xác minh là U9 5,530, A9 4,815, Uperm 4,175, Psham 69,887. Dù mọi truy vấn thiếu đều đạt 100, U9 tối đa 8,055. So Psham, U9 sửa 4.782.748.154 cặp và phá 64.539.842.233 cặp, đưa 127.411 lượt ảnh đúng vào và 2.037.314 ra top 200.

Trong 2.260/2.291 sketch khó, tỷ lệ ảnh nguồn thắng một ảnh khác cùng lớp tăng 8,74 và 10,63 điểm so A9 và Uperm. CI95 ghép theo 25 lớp 10.000 lần seed 42. Cận dưới vẫn dương nếu điền chênh tệ nhất cho 31 truy vấn thiếu. Ngay cả khi tính thuận lợi nhất, cận dưới tỷ lệ sửa ngoài nguồn so Uperm và U11 vẫn âm. H1 vững, H2 và H3 trượt, H4 chưa biết. Không suy hình dạng từ bố cục.

Dùng P194 đã đủ để tính cận đưa ảnh nguồn lên đầu, giữ thứ tự còn lại. Psham tăng nhiều nhất 0,1165. Cận cho năm ảnh đúng bất kỳ 1,770. Xem limits.md ở nhánh mã. Chuyển sang đánh giá mức độ các thay đổi tác động đồng thời nhiều ảnh cùng lớp.

Chạy launch, smoke, launch --start, pull --watch, interval, verify_prefix. Lần đầu lệch tối đa 1,19e−7 khi đảo gallery. Đệm số 0 ngoài ma trận 49×49 khắc phục sai lệch điểm. Uperm còn đổi bốn vị trí top 512 khi hòa nhưng không đổi tập ảnh. Giữ nguyên KD. Chưa đủ điều kiện chuyển tập.
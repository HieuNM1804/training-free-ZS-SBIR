# P209 · Độ dàn đều gây đảo hạng khi thay dãy logit sketch

Đã chấm 14.179 sketch, 17.100 photo Sketchy Ext-1 theo [kế hoạch](plan.md). Một CLIP ViT-B/32, RGB, truy vấn độc lập, một bộ 32.875 token, một cosine. Giữ nguyên mọi ảnh trùng. Tái lập đúng trên từng sketch bốn đại lượng của 9 hàng P203 và 3 hàng P206. Hai GPU ghi 38 lượt khác ở mức bit khi tráo gallery. Trong đó 30 lượt đổi vị trí ở ít nhất một mốc 100, 200 hoặc 512. Không có thay đổi thành viên top 200 trong phép kiểm tra này. Chênh lệch lớn nhất trên các chỉ số là 2,22 × 10⁻¹⁶. Thứ tự KD phụ thuộc cách phá hòa. Dùng thứ tự chuẩn, xem [bằng chứng](validation.json). Lần khởi động đầu trượt kiểm tra số học, đã sửa phần đệm và chuẩn hóa trước khi chấm lại, giữ nguyên ngưỡng.

| Can thiệp | mAP | mAP@200 |
|---|---:|---:|
| CLIP | 30,161 | 42,341 |
| FP | 69,159 | 77,421 |
| Psham | 70,353 | 78,495 |
| Best202 | 76,763 | 79,489 |
| Chỉ đổi độ dàn đều sketch | 59,184 | 73,008 |
| Chỉ đổi hướng còn lại của sketch | 69,794 | 77,356 |
| Đổi cả hai thành phần sketch | 52,119 | 66,755 |
| Đổi cả hai ở cả hai miền | 61,376 | 73,897 |
| Trừ trung bình sketch | 77,019 | 79,982 |
| Pearson hai phía | 76,890 | 79,632 |

Giữ nguyên thứ tự token. Đổi dãy logit bằng phép P206. Trong [phân rã](sources.md) q = a e + s u, chỉ đổi (a,s) làm mất 17,579 điểm, chỉ đổi u mất 6,969. Chênh 10,610 [6,685 đến 14,508] trên 21/25 lớp. Tương tác giữa thay sketch và thay photo giảm từ 10,380 còn −0,768 sau khi bỏ trục đều ở sketch. Hiệu giảm 11,148 [6,239 đến 16,308].

Theo [kiểm định bốn trạng thái](four-lock.md), trong 13.049.073.403 bộ ba từ đúng thành sai khi thay dãy sketch, ít nhất 8.017.073.309 (61,44%, CI95 của cận 54,91 đến 67,59) sai khi chỉ thay độ dàn đều và vẫn đúng khi chỉ thay hướng. Có 19/25 lớp với cận vượt 50%. Chiều ngược lại cho cận 28,98% trong số sửa được. Không giả định hòa bằng 0. Xem [số đếm](four-result.json). Đây là tác động của phép thay dãy P206, chưa xác định tỷ lệ lỗi tự nhiên do CLIP gây ra.

**Loại Center.** So với Best202, mAP tăng 0,256 [−0,203 đến 0,662], 17 lớp tăng, 5.746 sketch tăng và 8.427 giảm. mAP@200 tăng 0,493 [0,375 đến 0,614] ở 25 lớp. Có 54.439 ảnh đúng vào và 39.372 ra top 200. Sửa 2.831.104.518 và phá 3.019.747.302 bộ ba. Hạng nguồn trong lớp xấu thêm 4,26 [−0,20 đến 10,68]. Kết quả không xác lập hiệu quả sửa lỗi tự nhiên trên toàn bảng. Giữ mốc ProfileP 77,765 của P208 để tham chiếu, không mở Ext-2 hay TU.

[Kết quả](metrics.csv) · [Đối chứng ghép](paired.json) · [Tương tác](factorial.json) · [P215](../P215/README.md)

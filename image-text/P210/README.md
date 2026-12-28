# P210 · Tác dụng của β phía sketch bền khi đổi tiền tố

Ext-1, 14.179 sketch, 17.100 photo, 25 lớp. D là mẫu drawing và P là mẫu photo. Chữ đầu chỉ mẫu của sketch. Hai số theo thứ tự sketch rồi photo, 1 giữ β cuối, 0 bỏ. Cùng cách đọc FP, cùng từ điển 32.875 token, cosine hai căn xác suất. DP00 là RFP. Không chọn mẫu từ bảng này.

| Mẫu | 00 | 10 | 01 | 11 | 01 trừ 11 [CI95] | Lớp tăng | Cặp sửa / hỏng | Đúng vào / ra 200 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|DP|75.318|70.367|75.842|67.846|7.997 [4.889 đến 11.603]|22|6,972,533,286 / 1,179,587,472|806,424 / 646,771|
|DD|75.700|71.476|76.690|67.578|9.112 [5.772 đến 12.986]|22|7,820,500,622 / 1,323,535,715|865,127 / 672,246|
|PP|74.213|67.660|74.783|64.909|9.874 [6.471 đến 14.020]|24|7,688,633,881 / 1,043,440,711|854,762 / 657,497|
|PD|74.807|69.012|75.360|65.096|10.264 [6.530 đến 14.764]|24|7,949,793,739 / 1,100,419,040|826,188 / 604,782|

## Kết luận theo khóa

H1 và H2 đạt trên các ô đã đăng ký. 01 thắng 10 từ 5,214 đến 7,124 điểm, từ 18 đến 20 lớp tăng, cùng dấu ở cả bốn cặp mẫu. Riêng 00 trừ 10 tăng từ 4,224 đến 6,553 điểm. Tất cả tám so sánh bỏ β ở sketch có cận dưới CI95 dương. Phản đề đảo dấu khi đổi mẫu trượt. Chênh lệch giữa hai hiệu ứng 01 trừ 10 khi chuyển DP sang PD là −0,873 [−2,599 đến 0,781]. Chưa tách được miền ảnh khỏi vai trò truy vấn.

Giữ β photo khi đã bỏ β sketch, tức 01 trừ 00, chỉ tăng 0,525 đến 0,990 mAP. Ba trong bốn khoảng chứa 0. Số cặp làm hỏng vượt số sửa ở cả bốn ô, dù nhiều ảnh đúng vào top 200 hơn đi ra. Không dùng số cặp để suy ra mức tăng AP. Không chọn mẫu mới.

Lặp kiểm tra [P220](../P220/README.md) với mã 1110, chỉ sai khi cả hai phía bật β. Trong các cặp được sửa ở 01 so với 11, cận dưới là 64,70%, 71,41%, 65,58%, 69,11% lần lượt với DP, DD, PP, PD. Tất cả cận dưới CI95 đều trên 50%. Đây là tỷ lệ có điều kiện trên các tập cặp có thể khác nhau. Không phải tỷ lệ nguyên nhân trong toàn bộ lỗi hoặc chứng minh tương tác của biên liên tục.

Hai tiến trình kết thúc mã 0, chín mốc P203 và bốn ô DP P205 khớp bốn chỉ số từng truy vấn. Kiểm tra đảo gallery có 12 trong 60 bản ghi sai khác đổi vị trí trong 200, giữ thành viên. Sai số chỉ số tối đa 2,23 × 10⁻¹⁶. Giữ thứ tự KD gốc. Bootstrap ghép 25 lớp 10.000 lần seed 42. Xem [kế hoạch](plan.md), [đối chứng](factorial.json), [cặp](paired.json), [cận](templates.json) và [xác thực](validation.json). Tái lập cận bằng check.py --test --transfer ở nhánh P220.

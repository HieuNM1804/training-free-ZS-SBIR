# Tên đứng đầu có giải thích mức tăng khi thay từ điển?

22/12/2026 · Sketchy Ext‑1 phát triển · [Bảng phân rã](role_sharedcomp.md) · [Mã hậu kiểm](../../../experiments/ext1_pair_replay/role_sharedtop_report.py) · [Số liệu](role_sharedtop.txt) · [Can thiệp gốc](role_axisbound.md)

Dùng kết quả cũ trên cùng 14.179 sketch và 17.100 photo. Sau chấm, giải mã ID qua bảng băm token của CLIP. Kiểm tra lại thứ tự 355 ID chung và 32.520 ID riêng. Trên 8 lớp không có chính tả khớp hoàn toàn trong 355 từ chung, Z hơn W₀ 12,808 điểm với trung vị +0,013 và 50,49% truy vấn tăng. Với 17 lớp còn lại, trung bình −5,176 và trung vị −1,909. Trên toàn bộ truy vấn, trung bình +0,514 và trung vị −1,014, chỉ 30,43% truy vấn tăng.

| Lớp | Đúng tên ở hạng 1 sketch | W₀ | Z chỉ từ hạng 1 | Z bỏ hạng 1 phía sketch | Z |
|---|---:|---:|---:|---:|---:|
| bell |313/536|34,64|46,77|52,47|60,05|
| ray |0/468|15,45|29,42|29,42|31,42|
| volcano |7/504|41,23|61,48|80,97|80,84|
| windmill |79/598|23,45|37,96|55,80|63,27|
| tree |1/533|73,43|44,53|55,05|55,40|

Trên 8 lớp, 432 sketch có từ đứng đầu trùng tên đóng góp +3,23 điểm và 4.054 sketch còn lại đóng góp +9,58. Phép bỏ từ đầu của từng truy vấn giảm B1 toàn tập 7,52 điểm và Z 3,76 điểm. Giữ riêng từ đầu giảm 10,40 và 16,91 điểm. Bỏ từ đứng đầu khác với bỏ từ trùng tên lớp ở mọi hạng. Chưa loại được khả năng từ đúng nằm sâu và vẫn quyết định thứ hạng. Những phép chia lớp trong báo cáo là hậu kiểm và không quyết định bằng cách nào để truy hồi.

# Hai bản vẽ khác nguồn trong cùng lớp cùng chọn một photo

18/12/2026 · Sketchy Ext‑1 phát triển · [Kế hoạch](role_preference-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_preference.py) · [Dữ liệu](role_preference.npz) · [Bảng](role_preference.txt)

Với 123.750 cặp nguồn cùng lớp, xét hai bản vẽ lấy độc lập từ hai nguồn. Tính chính xác xác suất khi mỗi bản vẽ so hai photo. Mỗi nguồn có trọng số như nhau. Thắng ảnh nguồn bằng A + B/2 khi A là cả hai chọn đúng, B là cùng chọn một ảnh và C là cả hai chọn sai. Hòa tính nửa phiếu. Hai cột cuối đo xác suất một truy vấn thứ ba lặp lựa chọn chung khi xảy ra B.

| Đầu đọc | mAP toàn gallery | Thắng nguồn % | A % | B % | C % | Cùng lớp % | Khác lớp % |
|---|---:|---:|---:|---:|---:|---:|---:|
| CLS |30,16|55,61|14,37|82,49|3,14|92,32|88,27|
| Fixed-prefix |69,16|60,72|27,53|66,37|6,10|81,64|57,61|
| R |72,53|62,38|30,61|63,52|5,86|80,52|54,22|
| B1 |68,80|58,35|23,72|69,27|7,01|82,17|53,76|
| W0 |74,59|54,71|17,08|75,26|7,66|85,33|34,12|
| h |74,59|53,92|11,80|84,23|3,96|92,30|47,46|
| z |78,01|54,92|15,78|78,28|5,94|88,21|33,15|

So R, z kém 7,45 [6,36, 8,57] điểm phần trăm về chọn nguồn. Phần B/2 tăng 7,38 [5,78, 9,05] ở 25/25 lớp, C tăng 0,073 [−1,41, 1,47]. So W0, thắng nguồn chênh +0,21 [−0,47, 1,09]. Điều này gợi ý một ưu tiên chung phụ thuộc lớp ở z và rộng hơn ở CLS. Khác biệt đầu đọc giữa R và z chưa cô lập tác động của text. mAP và P@100 của cả bảy phương án khớp đánh giá đã lưu. Chẩn đoán không dùng kết quả ghép để sửa thứ tự.

[Hai bản vẽ cùng chọn một ảnh](role_preference.md) giải thích 7,38 trong 7,45 điểm phần trăm giảm ở chỉ số phân biệt nguồn từ R sang z. [Kiểm tra cơ chế](role_concord.md) cho thấy khi một tên chi phối cả bốn tích, trong các lần cùng chọn, trừ đóng góp tên đó khiến cả hai cùng đổi ảnh 54,26% nhưng chỉ 12,03% cùng đúng.

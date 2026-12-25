# P160 · Đảo thứ tự attention không dự báo đáng tin cậy lợi ích AP

**Bỏ ý tưởng dùng khoảng cách tới mặt hòa để can thiệp.** Trên 500 nguồn, 1.000 sketch khác các nguồn của P154 và P157, CLS động đổi thứ tự 10,585% cặp patch so với CLS đầu vào. Cặp gần mặt hòa dễ bị đổi hơn 16,940 điểm phần trăm [15,800, 18,077]. Đo theo khoảng cách key thuần đã giải thích phần lớn hiện tượng. Phần chênh của H1 là 0,789 [0,694, 0,888] điểm phần trăm.

|Đại lượng trong cùng nguồn|Tương quan [CI95]|
|---|---|
|Mức đảo so với prefix trừ mức đảo so với affine, so với AP của NP|−0,139 [−0,219, −0,053]|
|Cùng tín hiệu so với lợi ích cố định query riêng sketch, photo giữ nguyên NP|0,030 [−0,054, 0,118]|
|Cùng tín hiệu khi photo đã cố định query|0,051 [−0,017, 0,120]|
|Chênh tỷ lệ đảo gần trừ xa so với lợi ích cố định query riêng sketch|−0,023 [−0,114, 0,064]|

H1 đạt. H2, H3 không đạt. Không suy ra các cặp đổi ưu tiên vô hại. Mỗi cặp được tính như nhau dù nội dung đóng góp vào hướng cosine có thể khác hẳn. Tiếp theo cần kiểm tra thay đổi về nội dung qua phép so sánh với ảnh đúng và sai. Đo trên Kaggle CPU offline, 1 sketch mỗi lần, ghép với AP đã chấm ở P109. Không chạy phương pháp mới. Số liệu Ext‑1 đang phát triển. Bootstrap 25 lớp 10.000 lượt seed 42. Trong decision.json sau giá trị gốc và hai cận là min, max khi bỏ lần lượt từng lớp. Đã sửa mẫu số khi bỏ một lớp từ 25 sang 24, các ước lượng chính và CI giữ nguyên. Hàm đọc log lúc đầu tìm biến của phiên cũ, đã xác minh lại bằng số dòng, dòng kết thúc và SHA256 khớp toàn bộ.

[Kế hoạch](plan.md) · [Số liệu](decision.json) · [Tiền lệ](sources.md)

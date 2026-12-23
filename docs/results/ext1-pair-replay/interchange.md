# Thành phần riêng của từng patch chi phối sự thay đổi đối thủ giữa hai bản vẽ

Sketchy Ext‑1 phát triển · research/redraw-path-interchange trên e04f01ef · Tesla T4. [Kế hoạch](interchange-plan.md) · [GPU](../../../experiments/ext1_pair_replay/interchange.py) · [Dữ liệu](interchange.npz) · [CPU](../../../experiments/ext1_pair_replay/interchange_report.py) · [Bảng](interchange.txt)

Tại đầu đọc [R](radial.md), tách V thành U (trung bình 49 ô theo từng head) và D = V − U. A là attention ở lần đọc cuối. Với từng cặp từ cùng ảnh, thay đủ 8 tổ hợp, lấy trung bình đóng góp theo cả 6 thứ tự thay. Cách I ghép ô cùng vị trí, cách H dùng một hoán vị Hungarian chung cho 12 head để giảm khoảng cách bình phương giữa các D. H giảm chi phí ghép 19,91%. Các trạng thái lai dùng cho chẩn đoán sau trích xuất. Tuyệt đối không dùng bản vẽ khác khi truy hồi một ảnh.

Đích chính dùng [chỉ số đồng biến](paired_rivals.md). Gọi p là tỷ trọng tổn thất AP của R cho mỗi lớp sai. Với từng đầu đọc lai, lấy tích vô hướng p với nửa hiệu phân vị xác suất B1 và W0 cùng xếp sai của hai bản vẽ gốc. Tổng thay đổi nhân 100 bằng 5,850 ở toàn tập và 1,416 ở các cặp chênh AP tối đa 2,5 điểm trên cả ba hệ. Đây là đơn vị riêng của chỉ số. Các cột U, D, A dưới đây dùng cách ghép H.

| Chỉ số và cặp | Tổng | U | D | A | D trừ nửa tổng, CI95 |
|---|---:|---:|---:|---:|---:|
| Đồng biến, 35.852 |5,850|0,924|4,232|0,694|1,307 [1,055, 1,577]|
| Đồng biến, 8.749 |1,416|0,298|0,990|0,128|0,282 [0,208, 0,376]|
| Chênh AP tuyệt đối, 35.852 |21,511|4,176|14,924|2,411|4,169 [3,416, 4,951]|
| Chênh AP tuyệt đối, 8.749 |0,800|0,172|0,559|0,069|0,159 [0,091, 0,217]|

Với I, D trừ nửa tổng có cận dưới lần lượt 1,180, 0,258, 4,392 và 0,191. Đạt điều kiện kết luận trên cả hai cách ghép. H cho tỷ lệ D trên chỉ số đối thủ 72,3% và 69,9%. Tỷ lệ của A trên toàn bộ cặp là 11,9%. Cân đều nguồn rồi bootstrap 25 lớp truy vấn 5.000 lượt seed 42.

Đọc kết quả trong phạm vi phép can thiệp. D có thể chứa tín hiệu hình dáng, vị trí, cả ngữ cảnh từ attention ở các block trước. Phân rã chia đều tương tác, trạng thái lai có thể nằm ngoài phân bố. Không khẳng định D là lỗi hay có thể lấy lại phần trăm mAP tương ứng. Điều kiện khớp AP chỉ đại diện 11,64% tổn thất R.

Lượt GPU ban đầu mất phiên. Đã chạy lại từ đầu, lưu mốc sau mỗi 2.048 cặp. Hai đầu gốc giữ lô 64, sai số chi phí theo lớp tối đa 1,06 × 10⁻¹⁵. Khi nhóm 5 lô lai cho phép nhân ma trận, kiểm tra điều kiện lai đầu trên 64 cặp đầu cho sai số AP tối đa 2,97 × 10⁻⁶ so với lô 64. Chưa so mọi điều kiện lai ở hai cỡ lô.

# Tách tổng attention và độ lớn thông điệp có điều kiện

18/12/2026 · Sketchy Ext‑1 phát triển · research/patch-head-dependence · e04f01ef · Tesla T4. [Kế hoạch](role_factor-plan.md) · [Chạy GPU](../../../experiments/ext1_pair_replay/role_factor.py) · [Kiểm tra CPU](../../../experiments/ext1_pair_replay/role_factor_report.py) · [Bảng](role_factor.txt) · [Dữ liệu](role_factor.npz)

Với sᵢ là tổng attention của 12 head và mᵢ là thông điệp ở patch i, đặt bᵢ = mᵢ/sᵢ. Hướng dùng trong [phân rã trước](role_headspan.md) là tích √sᵢ/√‖bᵢ‖ sau khi trừ trung bình trên 49 vị trí và chuẩn hóa. Chỉ thay hướng chiếu trong L₁. b vẫn phụ thuộc tỷ lệ attention giữa các head. Động lực tách hệ số và chuẩn [Kobayashi và cộng sự, EMNLP 2020](https://aclanthology.org/2020.emnlp-main.574/).

| Hướng trước khi trừ trung bình | cos² với hướng gốc, photo / sketch | mAP | P@100 | Thắng nguồn % |
|---|---|---:|---:|---:|
| √s |0,935 / 0,715|72,298|77,985|62,375|
| 1/√‖b‖ |0,078 / 0,068|71,363|77,365|62,100|
| 1/√‖m‖ |0,571 / 0,472|71,956|77,848|62,379|

5.000 bootstrap 25 lớp ghép, seed 42. √s hơn 1/√‖b‖ 0,935 mAP [0,486, 1,383] nhưng hơn 1/√‖m‖ chỉ 0,342 [−0,107, 0,790] sau hiệu chỉnh đồng thời ba so sánh mAP. Hai cấu hình sau khi xét √s so với mẫu số gốc gần ngang nhau ở thắng nguồn, hiệu −0,004 [−0,100, 0,099] điểm phần trăm danh nghĩa. Hướng √s hơn A+B+G 1,149 mAP và 0,235 điểm phân biệt nguồn. Giả thuyết ưu thế trên cả hai đối chứng chưa đạt. Loại cả ba vì không vượt R hoặc CR. Không thể suy ra từ các số trung bình rằng hai cơ chế sửa cùng một lỗi. Cần kiểm tra trực tiếp trên từng cặp cùng nguồn.

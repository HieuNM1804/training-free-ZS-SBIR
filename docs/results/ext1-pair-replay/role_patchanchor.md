# Đổi truy vấn chọn cặp để kiểm tra thiên lệch

22/12/2026 · Ext‑1 phát triển · [Thiết kế](role_patchaxis-plan.md) · [Đổi dòng](role_patchswap-plan.md) · [Đổi người chọn](role_patchanchor-plan.md) · [Số liệu 1](role_patchaxis.txt) · [Số liệu 2](role_patchswap.txt) · [Số liệu 3](role_patchanchor.txt) · [Mã kiểm tra](../../../experiments/ext1_pair_replay/role_patchanchor_report.py)

14.179 sketch, 17.100 photo, giữ cả ảnh trùng. Sau khi chấm độc lập, lấy ba sketch A, S, T cùng lớp từ ba ảnh nguồn khác nhau. Đo độ biến thiên của 49 vector patch theo hướng từng photo sau khi loại phần nằm trong không gian sinh bởi vector gốc và trung bình patch. So sánh năng lượng này của ảnh đúng với ảnh sai gần nhất ở mỗi phía của bảng xếp hạng, hòa tính nửa phiếu. Chỉ đổi sketch quyết định cặp được xét. Chênh lệch A trừ S tính bằng điểm phần trăm tỷ lệ chọn đúng, kèm khoảng tin cậy 95% bootstrap ghép theo 25 lớp, 5.000 lần. Các số này không phải mAP.

|Sketch chọn cặp|B1|Z|
|---|---:|---:|
|A|+4,30 [2,89, 5,61]|−11,82 [−13,74, −10,08]|
|S|−4,31 [−5,84, −2,82]|+11,47 [9,76, 13,26]|
|T|−0,06 [−0,48, 0,35]|−0,24 [−0,58, 0,13]|
|Trung bình hai lượt A, S|−0,003 [−0,37, 0,36]|−0,18 [−0,41, 0,06]|

**Bác bỏ giả thuyết một sketch cùng lớp khác chứa tín hiệu tốt hơn nói chung.** Cả hai baseline đều đảo dấu khi đổi người chọn, với T thì cả hai khoảng nằm trong ±2 điểm đã định. Khi T chọn cặp, A và S lần lượt đạt 46,00% và 46,06% trên B1, 67,95% và 68,18% trên Z. Tín hiệu của Z trên cặp của T chưa cho thấy có thể cải thiện thứ hạng do chính A tạo ra. Cách chọn cặp gây thiên lệch trong chẩn đoán. Kết quả này chưa xác định một lỗi nội tại của CLIP. Nhãn và sketch khác chỉ dùng cho phân tích sau chấm. Không triển khai như một phương pháp truy xuất.

# Tách thứ tự và dãy trọng số sau hiệu chuẩn

23/12/2026 · `research/visual-direction-calibration` từ `4922e206`, Ext‑1 phát triển, Kaggle 2 T4. [Thiết kế](role_radorder-plan.md) · [MVP](role_dirgain.md) · [Z](../../../experiments/ext1_pair_replay/role_bradorder.py) · [B1 và W₀](../../../experiments/ext1_pair_replay/role_bradexact.py) · [CPU](../../../experiments/ext1_pair_replay/role_radorder_report.py) · [Bảng](role_radorder.txt).

Chẩn đoán phép chia cả độ khuếch đại hướng và khoảng cách từ tên đến tâm từ điển. Tách mỗi vector xác suất thành dãy giá trị đã sắp và thứ tự ID tên. Gán lại dãy cũ theo thứ tự mới hoặc dãy mới theo thứ tự cũ. B1 chỉ thay phía sketch. Hai hệ còn lại đổi đồng thời sketch và photo trong bảng.

| Hệ | Gốc | Chỉ thứ tự | Chỉ dãy giá trị | Cả hai | Hiệu thứ tự trừ dãy [CI95] |
|---|---:|---:|---:|---:|---:|
| B1 |68,803|68,806|68,887|68,894|−0,082 [−0,161, −0,009]|
| W₀ |74,587|67,721|73,578|68,213|−5,858 [−9,342, −2,879]|
| Z |75,101|65,552|71,298|63,442|−5,745 [−7,095, −4,423]|

Riêng việc đổi thứ tự tên trong Z làm giảm 2,51 điểm khi đổi sketch, 4,12 khi đổi photo và 9,55 khi đổi cả hai. Phần ngoài tổng hai thay đổi riêng là −2,92 [−4,30, −1,62] điểm. W₀ cho −3,42 [−5,53, −1,61]. Nếu chỉ thay dãy giá trị, phần này có CI chứa 0 ở cả hai. Kết quả gợi ý kiểm tra xem những tên nào thu hút cả sketch và photo sai lớp sau khi mất bán kính. Tương tác mAP còn có thể do phi tuyến của thứ hạng. Chưa đo trực tiếp số cặp sai do một tên cụ thể và chưa chứng minh nguyên nhân lỗi tự nhiên.

Ban đầu W₀ lệch do phép nhân khác kích thước lô. Đã chạy lại với phép nhân gốc và kiểm tra khớp AP, P@100 từng truy vấn ở cả hai đầu đối chứng. CI95 ghép theo 25 lớp, 5.000 lần, seed 42. Giữ nguyên 14.179 truy vấn và 17.100 photo kể cả ảnh trùng. Không áp dụng cho truy hồi.

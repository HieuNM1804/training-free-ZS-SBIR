# Đóng góp theo miền từ bốn thứ hạng quan sát trực tiếp

23/12/2026 · `research/visual-direction-calibration` từ `4922e206` · Ext‑1 phát triển. Phân tích hậu nghiệm CPU từ [thứ hạng đã chấm trên Kaggle](role_radorder.md) sau khi [đối chứng thang điểm](role_radround.md) bác bỏ phép gán lỗi riêng cho nhóm ảnh. [Mã](../../../experiments/ext1_pair_replay/role_radside_report.py) · [Bảng](role_radside.txt).

Gọi A, Q, G, D là AP trước can thiệp, đổi sketch, đổi photo và đổi cả hai. Phần sketch bằng (Q−A+D−G)/2 và phần photo bằng (G−A+D−Q)/2. Tương tác D+A−Q−G đã được chia đôi trong hai phần. Dùng từng AP thật, giữ nguyên hạng, không ghép điểm. Khoảng tin cậy 95% bootstrap ghép theo lớp 5.000 lần seed 42.

| Khi đổi thứ tự từ | Sketch | Photo | Sketch trừ photo [CI95] | Tương tác |
|---|---:|---:|---:|---:|
| W₀ |−3,836|−3,031|−0,805 [−3,215, 1,021]|−3,421|
| Z |−3,970|−5,579|+1,609 [−0,119, 3,164]|−2,920|

Riêng từng hệ chưa phân biệt được phía nào bị ảnh hưởng hơn. Hiệu của hai chênh lệch là +2,414 [0,862, 3,915]. Tương tác khi thay thứ tự âm hơn khi chỉ thay dãy giá trị ở cả W₀ lẫn Z. Cùng một thay đổi ở mỗi phía có thể cùng tác động trên các cặp khác nhau. Chưa chứng minh đây là lỗi tự nhiên hay gain có thể lấy lại.

## So sánh với thay đầu đọc thực tế

[Bảng kiểm tra](role_radbase.txt) · [Mã](../../../experiments/ext1_pair_replay/role_radbase_report.py) · [Bốn cấu hình gốc](role_crossbeta.md). Giữ 601 tên và toàn bộ dữ liệu Ext‑1. So với B1, thay sketch tăng 0,148 điểm, thay photo tăng 3,008 điểm. Thay cả hai tăng 5,785, phần tương tác 2,629 [0,286, 5,672]. Khi chia đôi tương tác, sketch đóng góp 1,463 và photo 4,322. Đây là quy ước phân bổ, không phải mức tăng nếu chỉ sửa một phía.

Để tránh dùng chung AP W₀ của một sketch, chia đôi theo ảnh nguồn trong mỗi lớp. Đo tương tác khi chuyển từ B1 sang W₀ trên một nửa và đối chiếu với độ lớn tương tác do đổi thứ tự trên nửa khác. Tương quan Pearson qua 25 lớp 0,088 và 0,068 khi đổi hai nửa. Hai phép thử đều có tương tác trung bình nhưng chưa có bằng chứng mạnh cho cùng một cơ chế theo lớp. Dùng chung gallery. Đây là phân tích thăm dò.

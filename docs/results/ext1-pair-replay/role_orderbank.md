# Tác dụng của thứ tự từ phụ thuộc vào phép can thiệp nào?

18/12/2026 · `research/word-order-transfer-test` · 4922e206 · Ext‑1 phát triển · Kaggle T4. [Kế hoạch](role_orderbank-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_orderbank.py) · [CPU](../../../experiments/ext1_pair_replay/role_orderbank_report.py) · [Bảy dòng log](role_orderbank-partial.json) · [Đối chứng z](role_orderdomains.md).

Tách tác dụng đổi thứ tự từ ở từng miền trong khi giữ phổ xác suất cuối và khối lượng mỗi nhóm từ. Nếu bốn tổ hợp là 00, 01, 10, 11, tác dụng sketch trừ tác dụng photo khi chia đều tương tác bằng chính 10 trừ 01. Hai hàng này có đủ trong log ở cả hai đầu đọc. W₀ có 601 tên, U dùng đều 33.121 từ, z dùng cùng bộ từ với U nhưng có prior khác. Dùng đầy đủ 14.179 sketch và 17.100 ảnh gốc, kể cả ảnh trùng.

| 10 trừ 01 | mAP | P100 | mAP@200 | P200 |
|---|---:|---:|---:|---:|
| W₀ |2,262|1,930|1,383|2,187|
| U |2,219|3,211|3,088|3,343|
| z |2,502|2,950|2,522|3,104|

Đã khôi phục đủ 8/8 dòng và kiểm tra lại [dữ liệu](role_orderbank.npz) trên CPU. [Kết quả đầy đủ](role_orderbank.txt) thay cho [log tạm](role_orderpartial.txt). Với W₀, CI95 cho mAP là [0,334, 4,361] và cho mAP@200 là [−0,944, 3,883]. Với U, hai khoảng là [0,698, 3,764] và [1,026, 5,312]. Một trong bốn khoảng chứa 0 nên chưa đạt tiêu chuẩn ổn định đã đặt trước.

Với z có đủ dữ liệu lớp. [Tách toàn MLP](../../../experiments/ext1_pair_replay/role_orderbalance_report.py) dùng [trạng thái gốc](role_bridge.npz) và [phổ giữ cố định](role_orderdomains.npz). Hiệu 10 trừ 01 ở mAP là +2,502 [0,697, 4,396] khi chỉ đổi thứ tự và +0,946 [−1,337, 3,284] với toàn MLP, sai biệt −1,555 [−3,958, 0,402]. Phần còn lại gồm thay đổi phổ, khối lượng nhóm và tương tác. Chưa xác nhận bất đối xứng cho toàn bộ MLP. [Bảng](role_orderbalance.txt). Không chọn phương pháp sửa riêng miền từ kết quả này.

## Đổi chiều khi can thiệp ở sketch

Trên mẫu cố định 1.024 sketch và 1.024 photo, 601 tên và CLS photo cuối, chuyển thứ tự ở sketch qua MLP làm tăng tỷ lệ đúng theo cặp lớp +0,466 [−0,054, 0,958] điểm phần trăm ở chiều chuẩn và −0,058 [−0,388, 0,272] ở chiều ngược. Hiệu +0,524 [−0,032, 1,064]. Cả ba khoảng còn chứa 0. Mẫu chưa cân bằng theo ID ảnh gốc, không phải mAP. [CPU](../../../experiments/ext1_pair_replay/role_reversedmlp_report.py) · [Bảng](role_reversedmlp.txt).


## Kiểm tra khi cân bằng ảnh nguồn và đổi vai trò truy vấn

[Kế hoạch](role_sourceorder-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_sourceorder.py) · [CPU](../../../experiments/ext1_pair_replay/role_sourceorder_report.py) · [Dữ liệu](role_sourceorder.npz) · [Kết quả](role_sourceorder.txt)

Ở mỗi cặp trong 300 cặp lớp, lấy 8.192 bộ bốn ảnh, cân bằng theo ID nguồn. Khi lấy ảnh dương cùng lớp khác nguồn, tác dụng của thay thứ tự ở sketch trừ tác dụng ở photo là +0,681 [0,035, 1,340] điểm phần trăm theo chiều sketch tìm photo, −0,089 [−0,407, 0,278] khi đảo chiều và +0,054 [−0,006, 0,143] khi ghép đúng cả hai cặp. Đây là độ chính xác theo cặp, không phải mAP. Đối chứng cùng nguồn cũng chỉ có chiều thuận có CI hoàn toàn dương. Tác dụng trung bình theo miền +0,296 [−0,140, 0,744] còn chênh theo vai trò truy vấn +0,385 [0,115, 0,661] ở điều kiện khác nguồn. Chưa có cơ sở quy lỗi riêng cho sketch. Đổi thứ tự ở cả hai miền cải thiện cả ba phép đo so với giữ thứ tự trước MLP. Đây là phân tích cơ chế của z, không phải ứng viên vượt z.

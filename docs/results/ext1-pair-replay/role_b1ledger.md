# Từ B1 tới z, nhóm lỗi nào thật sự giảm?

22/12/2026 · `research/b1-fixed-risk-transfer` · Nền `4922e206` · Sketchy Ext‑1 phát triển · [Biểu đồ tương tác của 25 lớp](role_b1plot.html) · [Thiết kế ban đầu](role_b1ledger-plan.md) · [Đổi mốc phân nhóm](role_b1ledger_b-plan.md) · [W₀](role_b1ledger.txt) · [B1](role_b1ledger_b.txt).

**Tín hiệu ổn định nhất khi chuyển từ B1 đến W₀ hoặc z nằm ở các đảo hạng dù cả ba ảnh đều ưu tiên đúng khi chỉ xét hai tên đại diện.** Mức cải thiện trong nhóm này ở z so với B1 dương trên 25/25 lớp theo cả hai mốc phân nhóm. Một phần lợi ích của z đến từ độ lớn vector photo, dù gọi cùng tên và giữ nguyên hướng. Chưa có bằng chứng rằng sửa toàn bộ ảnh về cùng một mức tự tin sẽ có lợi.

## Giữ cùng định nghĩa lỗi ở hai đầu mỗi phép so

[Phân tích trước](role_b1risk.md) dùng từng đầu đọc để lấy hai tên i,j sau khi biết lớp đúng và lớp đối thủ. Lần này xác định tên bằng **một hệ cố định** kể cả khi chấm hệ còn lại. Bốn phần nguồn độc lập theo ID và cách chia phần mất được giữ nguyên. Tất cả các hệ xuất vector từng ảnh trước khi chấm, nhãn không đi vào biểu diễn. Với từng bộ ba gồm sketch, photo đúng và photo sai, xét ba nhóm loại trừ nhau.

1. **Sketch** đặt i thấp hơn hoặc bằng j.
2. **Photo** có ít nhất một ảnh không ưu tiên tên tương ứng, còn sketch ưu tiên đúng.
3. **Cả ba đúng** nghĩa là sketch và photo đúng đều ưu tiên i, photo sai ưu tiên j trong phép đo hai tên.

Khi ảnh sai đứng trên ảnh đúng, ghi 1/(số ảnh đúng × hạng của ảnh đúng) vào nhóm của bộ ba đó. Hiệu giữa hai tổng mất của một nhóm chính là đóng góp của nhóm vào thay đổi AP. Phần mất còn có thể thay đổi do hạng ảnh đúng đổi dù bộ ba vẫn đảo. Không diễn giải thành số lượng bộ ba đã sửa. Cột “Cả ba đúng” cũng không cho biết khi suy luận nên dùng hai tên nào.

## Kết quả

Mọi ô đóng góp đơn vị điểm mAP@all. Số dương cho biết giảm phần mất. Hai bảng dùng đúng cùng AP ở từng truy vấn. Các đại lượng xem cùng [h và z](refine_audit.md), [từ điển và prior](refine_measure.md). U dùng trọng số đều trên 33.121 tên. h giữ hướng z nhưng chuẩn L1. W₀ và B1 chỉ dùng 601 tên. B1 gốc k=601, β=30.

| Lấy W₀ phân nhóm | Sketch | Photo | Cả ba đúng | Δ mAP |
|---|---:|---:|---:|---:|
| B1 → W₀ |−2,784|+0,051|+8,518|+5,785|
| B1 → z |−1,370|+0,474|+10,107|+9,211|
| W₀ → z |+1,414|+0,423|+1,589|+3,426|
| W₀ → U |+3,017|+0,315|−2,729|+0,602|
| U → z |−1,603|+0,109|+4,318|+2,824|
| h → z |+0,337|+0,047|+3,035|+3,420|

| Lấy B1 phân nhóm | Sketch | Photo | Cả ba đúng | Δ mAP |
|---|---:|---:|---:|---:|
| B1 → W₀ |−0,933|+0,256|+6,462|+5,785|
| B1 → z |+0,356|+0,559|+8,295|+9,211|
| W₀ → z |+1,289|+0,304|+1,834|+3,426|
| W₀ → U |+2,117|+0,182|−1,696|+0,602|
| U → z |−0,828|+0,122|+3,529|+2,824|
| h → z |+0,583|+0,096|+2,741|+3,420|

### Ba kết luận có đối chứng

- **B1 → W₀.** Nhóm cả ba đúng đóng góp +8,518 [5,899, 11,312] theo mốc W₀ và +6,462 [4,144, 9,042] theo mốc B1. Hiệu giữa nhóm này và phần còn lại đều dương, lần lượt +11,251 [8,679, 14,073] và +7,139 [4,334, 10,115]. Phần của sketch âm qua CI chỉ ở mốc W₀. Đổi mốc sang B1 cho −0,933 [−2,559, 0,953]. Không khẳng định W₀ gây hại một cách ổn định cho nhóm sketch.
- **W₀ → z.** Bác bỏ việc gọi riêng nhóm sketch là nguồn tăng chính theo tiêu chí đã đăng ký. Hiệu nhóm sketch trừ hai nhóm kia có CI chứa 0 ở cả hai mốc. Khi chỉ mở rộng danh sách đồng đều W₀ → U, ưu thế của nhóm sketch có CI dương theo cả hai mốc, nhưng tổng tăng chỉ 0,602 [−4,136, 6,290]. Đổi từ U sang z trên cùng từ điển lại cho ưu thế ở nhóm cả ba đúng. Mở rộng từ điển và thay đổi phân bố trên cùng từ điển có tác dụng khác nhau.
- **h → z.** Chỉ độ dài photo có thể đổi thứ tự trong số thực. Cả ba đúng đóng góp +3,035 [1,719, 4,364] hoặc +2,741 [1,447, 4,113] trong tổng +3,420. Hiệu nhóm này trừ phần còn lại vẫn dương ở cả hai mốc, +2,651 [1,011, 4,276] hoặc +2,062 [0,489, 3,613]. Một ảnh có thể chọn đúng trong phép thử hai tên nhưng độ dài của nó vẫn làm thay đổi AP. Đây là kết quả về tác dụng theo nhóm của một can thiệp xác định. Giảm tác động nhầm của một tên thứ ba cụ thể cần phép kiểm tra riêng.

## Đối chứng mạnh B1 × W₀

[Đăng ký](role_b1strong-plan.md) · [Mốc B1](../../../experiments/ext1_pair_replay/role_b1strong.py) · [Mốc W₀](../../../experiments/ext1_pair_replay/role_b1strong_w.py) · [Tổng hợp](../../../experiments/ext1_pair_replay/role_b1strong_report.py) · [Bảng](role_b1strong.txt) · [Dữ liệu B1](role_b1strong.npz) · [Dữ liệu W₀](role_b1strong_w.npz).

Giữ đúng công thức B1 × W₀ đã có. Mốc này hơn W₀ 0,080 [−0,840, 1,098]. Không đạt tiêu chí kết luận một nhóm tăng và nhóm kia giảm theo cả hai mốc. Chênh z so với B1 × W₀ là +3,346 [0,616, 6,883] trên Ext‑1, phân bổ như sau.

| Phân nhóm theo | Sketch | Photo | Cả ba đúng | Cả ba đúng trừ phần còn lại |
|---|---:|---:|---:|---:|
| B1 |+1,117 [−0,023, 2,836]|+0,275 [0,026, 0,592]|+1,953 [0,422, 4,122]|+0,561 [−1,059, 2,333]|
| W₀ |+0,717 [−0,559, 2,531]|+0,309 [0,075, 0,626]|+2,320 [0,851, 4,091]|+1,295 [−0,004, 2,647]|

**Nhóm cả ba đúng có đóng góp dương theo cả hai mốc. Chưa xác nhận nó chi phối khi so với đối chứng mạnh.** Hơn trên 14/25 hoặc 17/25 lớp trong nhóm này, tùy cách xác định tên. Trên tổng mAP, z hơn ở 13/25 lớp, trung vị +0,066. Ba lớp có tổng đóng góp dương lớn nhất chiếm 75,08% tổng phần dương. Đặt trọng số truy vấn của ba lớp đó bằng 0 sau khi xếp hạng cho +0,584 trên các lớp còn lại. Tất cả ảnh vẫn có mặt trong gallery. Cách tính này kiểm tra độ nhạy với phân bố lớp, không thay thế điểm gốc. Sai lệch lớn nhất của ngân sách mốc mạnh dưới 2,01 × 10⁻⁷.

### Phạm vi và tái lập

CI95 bootstrap ghép 25 lớp truy vấn, 5.000 lần seed 42, giữ nguyên gallery và phần đo tên. Cùng 14.179 sketch và đủ 17.100 photo có bản trùng. Sai số lớn nhất khi tái tạo AP từng truy vấn dưới 1,95 × 10⁻⁷. Tổng AP khớp từng lớp với [lần đo trước](role_metricshift.txt). Cách đo dùng nhãn để chọn đại diện sau chấm và phân nhóm, không dùng làm thuật toán. Tên có ích trên nửa ảnh này cũng có thể là từ chỉ bối cảnh. Cả hai mốc dùng cùng một nguồn tên. Không suy rộng sang dữ liệu ngoài Ext‑1.

[Mã chính](../../../experiments/ext1_pair_replay/role_b1ledger.py) · [Đối chứng](../../../experiments/ext1_pair_replay/role_b1ledger_ctrl.py) · [Thống kê](../../../experiments/ext1_pair_replay/role_b1ledger_report.py) · [Kết quả 1](role_b1ledger.npz) · [Kết quả 2](role_b1ledger_ctrl.npz) · [Thay mốc](../../../experiments/ext1_pair_replay/role_b1ledger_b.py) · [Đối chứng](../../../experiments/ext1_pair_replay/role_b1ledger_b_ctrl.py) · [Đối chiếu](../../../experiments/ext1_pair_replay/role_b1ledger_b_report.py) · [Kết quả 3](role_b1ledger_b.npz) · [Kết quả 4](role_b1ledger_b_ctrl.npz) · [Mã biểu đồ](../../../experiments/ext1_pair_replay/role_b1plot.py) · [Quy trình](role_address_replay.md).

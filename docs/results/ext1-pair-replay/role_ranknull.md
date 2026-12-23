# Vì sao thứ tự ưu tiên đảo khi bỏ lớp đích?

23/12/2026 · `research/source-excluded-kernel` trên `4922e206` · Ext‑1 phát triển, CPU từ các bảng 601 tên đã lưu. [Cận](role_pairbound-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_pairbound_report.py) · [Bảng](role_pairbound.txt) · [Bỏ lớp](role_pairloo-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_pairloo_report.py) · [Bảng](role_pairloo.txt) · [Đối chứng âm](role_ranknull-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_ranknull_report.py) · [Bảng](role_ranknull.txt).

Mỗi trong 180.300 cặp tên có hai thứ hạng cố định trên 17.100 photo. So với bốc ngẫu nhiên một tên, mức tăng cho từng cặp khi biết lớp bằng nửa trị tuyệt đối của chênh lệch AP. Lấy kỳ vọng cho cận U. Với ưu tiên cố định theo cặp, cộng chênh lệch có trọng số qua lớp trước khi lấy trị tuyệt đối cho cận V. Đây là phép đo có nhãn trên cùng gallery.

| Hệ | Cân cặp | U | V | V/U | Bỏ lớp đích |
|---|---|---:|---:|---:|---:|
| B1 | Đều |2,58|0,54|20,79%|−1,46|
| W₀ | Đều |2,25|0,51|22,53%|−1,26|
| B1 | Theo xác suất |14,51|11,87|81,82%|−5,08|
| W₀ | Theo xác suất |18,65|16,79|90,04%|−8,00|

Cân theo xác suất dùng hai lần rút độc lập từ trung bình sketch mỗi lớp. Bỏ lớp đích lấy dấu theo 24 lớp kia. Phân vị khi giải lại V trong từng mẫu bootstrap bị thiên lệch lạc quan, không dùng làm khoảng tin cậy tổng quát hóa.

## Kiểm tra hiện tượng đảo dấu trên cùng gallery

Với một thứ hạng, mỗi photo thuộc một lớp nên tổng P@K của 25 lớp bằng 1. Với hai thứ hạng, gọi Δc là chênh P@K của lớp c. Tổng chênh của 24 lớp khác bằng −Δc. Chọn tên theo tổng đó luôn chọn phương án tệ hơn ở lớp c nếu Δc khác 0. Kiểm chứng đúng với P@100 và P@200 của đủ 601 tên ở cả hai hệ.

AP không thỏa đẳng thức trên. Để đo hiệu ứng tương tự, lấy mức tăng so chọn ngẫu nhiên chia cho U, theo phần trăm, khi bỏ lớp đích. Số âm chỉ mức thua chọn ngẫu nhiên. Cột đầu cân đều mọi cặp và lớp. Cột sau cân cặp theo xác suất trong cả lớp đích lẫn tham chiếu.

| Thứ hạng | Cân đều | Theo xác suất |
|---|---:|---:|
| B1 |−56,71|−34,99|
| Ngẫu nhiên, trọng số B1 |−91,03|−15,93|
| W₀ |−56,03|−42,88|
| Ngẫu nhiên, trọng số W₀ |−91,03|−8,28|

Một bộ 601 danh sách hoán vị ngẫu nhiên với đủ ảnh và đúng số lượng từng lớp đã tạo ra hiệu âm khi cân đều. Khi xáo ID tên riêng trong từng lớp và giữ nguyên phổ AP của lớp đó, trung vị qua 50 lượt gần 0 ở B1 (−0,06%) và W₀ (−0,46%) khi cân đều. Dấu âm không đủ để kết luận lỗi CLIP. Đối chứng không xác định được tỷ trọng do hiệu ứng chung gallery trong dữ liệu thật. Không dùng mức đảo dấu làm lý do xây cơ chế mới. Trên các cặp ứng viên thật ngoài hai tên đầu, kiểm tra thêm [độ phủ](role_pairloo.txt) cho thấy các cặp có tham chiếu khác lớp khác 0 chỉ chiếm 18,61% cận B1 và 7,62% cận Z.

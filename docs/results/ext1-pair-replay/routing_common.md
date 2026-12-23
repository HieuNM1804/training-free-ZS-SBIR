# Phần dịch chuyển lặp lại ở 23 lớp khác

[Kế hoạch](routing_common-plan.md) · [Mã](../../../experiments/ext1_pair_replay/routing_common.py) · [Số liệu](routing_common.npz) · [Kiểm tra](../../../experiments/ext1_pair_replay/routing_common_report.py) · [Kết quả](routing_common.txt)

Ext‑1 phát triển, nhánh `research/routing-value-projection` nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Kaggle T4. Dùng các cặp sai ở F với trọng số trong [phân rã theo lớp](routing_class.md). Đối chiếu biên toàn phần với lượt trước, sai số lớn nhất 3,38 × 10⁻⁷. Trên bốn truy vấn ở lô đầu, đối chiếu trực tiếp với phép liệt kê các cặp có đảo. Giữ toàn bộ photo, kể cả bản trùng.

Với ảnh đúng i và ảnh sai j đang đứng trước i, lấy nửa hiệu thay đổi cosine theo chiều can thiệp giữa i và j. Thành phần chung là trung bình đại lượng đó trên sketch của 23 lớp ngoài lớp i và j, mỗi lớp một phiếu. Tương tác là phần còn lại. Chỉ dùng đối chứng này để chẩn đoán. Bootstrap ghép 25 lớp, 5.000 mẫu, seed 42, giữ cố định các nhóm đối chứng và gallery.

| Thay đổi biên trên các cặp sai | Tổng | Chung | Tương tác [95%] |
|---|---:|---:|---:|
| Sketch | −0,004868 | −0,005452 | +0,000584 [−0,000518, 0,001442] |
| Photo | +0,004048 | +0,003103 | +0,000945 [−0,000247, 0,002104] |
| Photo trừ sketch | +0,008916 | +0,008555 | +0,000361 [−0,001036, 0,001876] |
| Chênh hai miền trên tiếp tuyến đơn vị | +0,033924 | +0,034088 | −0,000164 [−0,004977, 0,004959] |

Tỷ lệ 95,95% là tỷ số hai trung bình có dấu. Không diễn giải thành tỷ lệ cặp sửa đúng hay tỷ lệ mAP. Kết quả bác bỏ lý do ban đầu để tiếp tục phát triển phép chiếu này. Chưa đủ bằng chứng rằng phần riêng theo truy vấn đem lại lợi ích ở phía photo. Điều kiện chọn cặp sai có thể khuếch đại đóng góp chung. Cần kiểm tra cả cặp đúng bị đảo và thay đổi thứ hạng giữa các ảnh đúng.

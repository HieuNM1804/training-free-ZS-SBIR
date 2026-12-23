# Phân biệt lớp và ảnh nguồn trên cùng danh sách xếp hạng

[Kế hoạch](routing_class-plan.md) · [Mã](../../../experiments/ext1_pair_replay/routing_class.py) · [T4](routing_class.npz) · [Kiểm chứng](../../../experiments/ext1_pair_replay/routing_class_report.py) · [Bảng đầy đủ](routing_class.txt)

Ext‑1 phát triển, `research/routing-value-projection`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, Tesla T4. Giữ đủ 14.179 sketch và 17.100 photo. Dùng nửa chênh giữa [can thiệp và phản chiếu cùng góc](routing_mirror.md). Đây là phép đo chẩn đoán. AP khớp trên từng truy vấn ở cả năm điều kiện với sai số tối đa 2,06 × 10⁻⁷.

| Miền can thiệp | AP tổng, điểm | Phần số hạng ảnh nguồn | Phần ảnh đúng còn lại | Tỷ lệ thắng trong lớp, điểm % |
|---|---:|---:|---:|---:|
| Sketch | −1,4372 | −0,0027 | −1,4346 | −0,320 [−0,764, 0,102] |
| Photo | +0,6450 | +0,0008 | +0,6442 | −0,521 [−0,774, −0,279] |
| Photo trừ sketch | +2,0822 | +0,0035 | +2,0788 [0,697, 3,456] | −0,201 [−0,766, 0,374] |

Ảnh nguồn có trọng số nhỏ theo định nghĩa AP. Tách số hạng tại thứ hạng của nó vẫn giữ nguyên đóng góp của ảnh nguồn vào precision của các hạng sau. Kiểm tra độc lập bằng tỷ lệ ảnh cùng lớp xếp sau ảnh nguồn cho thấy lợi ích AP ở phía photo đi kèm suy giảm khả năng chọn đúng ảnh đã dùng để vẽ. Tỷ lệ gốc là 62,94%.

Đối với mọi cặp đảo ở F, trọng số bằng 1/(số ảnh đúng × hạng ảnh đúng). Hiệu ứng trên biên đúng trừ sai của photo là +0,00405, sketch −0,00487. Chênh hai miền +0,00892 [0,00137, 0,01716]. Sau khi chuẩn hóa tiếp tuyến từng ảnh về độ dài 1, chênh vẫn dương +0,03392 [0,00547, 0,06559], dương ở 20/25 lớp. Đây là độ dịch cosine trên mỗi đơn vị tiếp tuyến, không phải số điểm AP. Đặc biệt, biên photo ở tiếp tuyến đơn vị so với trung bình mọi ảnh sai lại giảm 0,01003 [0,00096, 0,01903]. Các cặp gây lỗi có hành vi khác trung bình toàn gallery. Bootstrap ghép theo 25 lớp, 5.000 lần, seed 42, gallery cố định.

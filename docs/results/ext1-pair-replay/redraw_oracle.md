# Phiếu lớp và khả năng phục hồi AP khi biết nhãn

[Kế hoạch](redraw_oracle-plan.md) · [Mã chẩn đoán](../../../experiments/ext1_pair_replay/redraw_oracle.py) · [Số liệu](redraw_oracle.npz) · [Phân tích](../../../experiments/ext1_pair_replay/redraw_oracle_report.py) · [Bootstrap](redraw_oracle.txt)

Ext‑1 phát triển, T4, `research/redraw-routing-factorial` gốc `e04f01ef40504c31c564b8cfdf6853175ac83488`. Dùng nhãn và trung bình photo theo lớp bỏ ảnh nguồn khi chọn phiếu. Không phải kết quả truy hồi hợp lệ. Mọi AP vẫn so trên nguyên 17.100 photo. Khoảng 95% bootstrap 25 lớp, 5.000 lần, seed 42, giữ gallery, phép chọn và đối chứng ngẫu nhiên cố định.

| Nhóm có can thiệp | F trong nhóm | Đọc đúng ô theo nhãn | Ngẫu nhiên cùng số ô | Thay đổi toàn tập với nhãn |
|---|---:|---:|---:|---:|
| Thua cả hai block, từ hai phiếu đúng |29,38|68,18|25,72|+3,68 [2,76, 4,68]|
| Có ít nhất một phiếu đúng |72,71|84,50|68,50|+11,15 [8,94, 13,54]|

Trên 1.345 sketch ở dòng đầu, chênh quy toàn tập giữa chọn theo nhãn và ngẫu nhiên là +4,03 [3,03, 5,09]. Việc biết các ô nào chứa bằng chứng thật sự có giá trị. Nhãn và photo tính tâm cũng liên quan trực tiếp đến mục tiêu AP nên số này không chứng minh có thể chọn ô chỉ từ một sketch. Cần kiểm chứng khả năng phân biệt phiếu bằng đại lượng không nhãn trong cùng ảnh. Không coi đây là trần của các kiến trúc khác.

# Sự đảo chiều đã có khi thay một ô

[Kế hoạch](context_sum-plan.md) · [Dữ liệu T4](context_flip.npz) · [Mã CPU](../../../experiments/ext1_pair_replay/context_sum_report.py) · [Bootstrap](context_sum.txt)

Ext‑1 phát triển, `research/local-head-crossover`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Giữ độ lớn M và thay hướng từ M sang U. AP khi đọc riêng tăng 0,714 [0,409, 0,999] sau khi tính theo độ lớn của M, nhưng AP toàn ảnh giảm 0,832 [0,380, 1,332]. Cộng các thay đổi AP khi thay từng vị trí một được −0,631 [−1,113, −0,188], trong đó ô có nét đóng góp −0,531 và ô phẳng −0,100. Phần không cộng tính còn −0,201 [−0,239, −0,167]. Bác bỏ giả thuyết nó chiếm đa số. Thay cùng lúc các ô có lợi khi giữ 48 ô khác cải thiện 1,654 so với 1,735 dự báo cộng. Chọn theo nhãn chỉ để phân tích. 5.000 bootstrap theo 25 lớp, seed 42. Không quy phần dư AP cho tương tác trong encoder. AP thay riêng dùng float64 và quy tắc hòa ổn định, AP toàn ảnh dùng evaluator gốc. Chênh F tối đa 0,00216 điểm.

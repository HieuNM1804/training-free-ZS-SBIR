# MLP tăng biên ở hai phía của cặp với tốc độ khác nhau

[Kế hoạch](ink_depth-plan.md) · [GPU](../../../experiments/ext1_pair_replay/ink_depth.py) · [CPU](../../../experiments/ext1_pair_replay/ink_depth_report.py) · [Dữ liệu](ink_depth.npz) · [Thống kê](ink_depth.txt)

Ext‑1 phát triển, 35.852 cặp cùng nguồn. Sai số tái lập biên cuối 7,09 × 10⁻⁸. So bản có tỷ lệ phần chung cao với bản có tỷ lệ thấp. Biên đo trên vị trí có nét trước khi áp trọng số attention cuối. [Phân tích bổ sung](ink_effect.txt) và [mã](../../../experiments/ext1_pair_replay/ink_effect_report.py) cho thấy bước áp trọng số thu hẹp chênh 0,00145 [0,00061, 0,00243].

Với mẫu số riêng từng trạng thái, từ block 9 tới hết block 11, hai phía tăng 0,07789 và 0,10809. Chênh −0,03020 chiếm 68,1% chênh cuối −0,04435. Khi giữ mẫu số cuối, chênh −0,03767 chiếm 84,9%, gồm MLP −0,04665 [−0,06213, −0,03414] và attention +0,00898 [0,00625, 0,01230]. Cả hai phép đọc qua kiểm định quá nửa và MLP âm hơn attention, kể cả trên 2.225 cặp cùng số ô phẳng. Không suy tỷ lệ mAP từ biên. Đây là phân rã trên đường đi thực, chưa đo hiệu ứng khi thay MLP.

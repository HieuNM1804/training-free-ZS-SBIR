# P146 · Lỗi xuất hiện ở nhiều tầng khi CLIP gốc cũng sai

Trên 14.179 sketch Ext‑1, xét riêng bộ ba mà FP, Qproj và QM cùng xếp sai nghiêm ngặt. Chia theo CLIP gốc sai hay không âm. Tính tỷ trọng mất AP của FP, không đếm tần suất ảnh. Trong nhóm thứ nhất, 46,05% phần mất AP đã sai đồng thời ở B9, B10 và A11. Nhóm còn lại là 32,14%. Chênh lệch giữ dấu qua cả ba vùng hạng. Tuy nhiên tỷ trọng sai mới lúc cộng attention 11 chênh −0,88 điểm [−2,63 đến +0,97]. **Bác giả thuyết kép** theo [kế hoạch](plan.md).

| Hạng FP | Chênh sai cả ba tầng | Chênh đảo tại A11 | Chênh sửa tại A11 | D dai dẳng trừ phần còn lại |
|---|---:|---:|---:|---:|
|all|13.91784 [10.18727, 18.13384]|-0.87839 [-2.62652, 0.96520]|-1.27787 [-2.43221, -0.31665]|0.00851 [0.00577, 0.01100]|
|1-200|14.28427 [9.96294, 18.77484]|1.46845 [-1.04094, 4.61311]|-1.82965 [-3.40107, -0.59926]|0.00715 [0.00358, 0.01106]|
|201-1000|14.05547 [9.98031, 18.55996]|0.55673 [-1.44872, 2.88887]|-1.68965 [-2.92801, -0.71652]|0.00873 [0.00551, 0.01200]|
|1001+|13.75241 [9.90490, 18.07345]|-1.41737 [-3.13183, 0.32869]|-1.12833 [-2.29132, -0.11544]|0.00859 [0.00549, 0.01139]|

Ba cột đầu dùng điểm phần trăm. Cột cuối kiểm định trực tiếp hiệu D của P145 theo biên cosine, trên toàn giao sai không chia theo CLIP. D ít âm hơn ở nhóm dai dẳng, nhưng chọn nhóm bằng chính dấu B10 và A11 có thể ảnh hưởng độ lớn. Không coi đây là tác động nhân quả. Hòa được tính ở phía không âm, cận khối lượng hòa dưới 0,001 điểm phần trăm ở mỗi vùng. CI95 ghép lớp, 10.000 lượt seed 42, chưa hiệu chỉnh đa kiểm định. Chạy check.py từ workspace với 142 phần P113b, validation.json và P145/decision.json. Giữ P144 nguyên trạng. Cần đo chéo hai phía và xác định nhóm trước can thiệp ở thí nghiệm kế tiếp.

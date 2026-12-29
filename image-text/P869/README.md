# P869 · S05, hạ từ mạnh nhất làm mất gì?

[Thiết kế](plan.md) · [Bảng ghép lớp](results.csv) · [Xác minh](manifest.json). Mẫu P630, 1.000 / 840 sketch, đủ gallery. Khớp DD theo truy vấn. Gọi u là phân bố đều. Tách x = u + r d với r = ‖x − u‖₂. Thay bán kính và hướng lần lượt theo cả hai thứ tự rồi lấy trung bình hiệu ứng AP. Bán kính của một sketch chỉ co giãn mọi điểm quanh 1/V, bảo toàn hạng trong số học chính xác. Khi hạ xác suất từ đầu xuống bằng từ thứ hai rồi chuẩn hóa lại, mAP đổi như sau.

|Can thiệp|Ext‑1|Ext‑2|
|---|---:|---:|
|Sketch|−0,287|−0,158|
|Photo|−1,230|−1,535|
|Phần hướng của photo|−2,106 [−2,976, −1,277]|−3,487 [−5,757, −0,962]|
|Phần bán kính của photo|+0,876 [−0,268, 1,976]|+1,952 [−1,124, 4,843]|
|Hướng photo trừ hướng sketch|−1,819 [−2,696, −0,968]|−3,329 [−5,782, −0,707]|

Bác bỏ giải thích chỉ do bán kính khi hạ từ đầu. Chưa thể kết luận giảm bán kính tự thân có lợi. Hướng gồm cả nhận dạng từ và tỉ lệ giữa các từ, chưa chỉ ra phần ngữ nghĩa hay trừu tượng hóa. Các phản thực không nhất thiết là xác suất. Không dùng làm điểm đề xuất. Bootstrap ghép lớp 10.000 lượt, seed 42.

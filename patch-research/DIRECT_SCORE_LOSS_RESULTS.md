# Làm phẳng phân bố từ cứu được truy vấn khó nhưng giảm mAP

[Giao thức bd2de26b](DIRECT_SCORE_LOSS_PROTOCOL.md) · [Mã b53e8258](patchstudy/direct_score_loss.py) · [Ext-1](patchstudy/direct_score_loss_1.json) · [Ext-2](patchstudy/direct_score_loss_2.json)

Trên [nhóm FP mạnh và P376 không có kết quả đúng](DIRECT_GAP_RESULTS.md), giảm hệ số của photo từ 90 xuống 45 giữ sketch ở 90 cho ít nhất một ảnh đúng ở 109/217 và 81/161 lượt. Trung bình có 6,95 và 5,78 ảnh đúng trong 200 kết quả. Tuy nhiên, mAP toàn tập giảm 2,69 [1,56, 3,97] / 3,85 [1,80, 6,10] điểm. Tỷ lệ không có ảnh đúng trên toàn tập thay đổi −0,03 / +0,07 điểm phần trăm. **Loại phép làm phẳng đồng loạt.**

| So khớp Q và B trừ dòng FP | Ext-1 mAP@all | Ext-2 mAP@200 | Lượt có lại ảnh đúng Ext-1 | Lượt có lại ảnh đúng Ext-2 |
|---|---:|---:|---:|---:|
| FP | 69,16 | 64,69 | 217 | 161 |
| Cosine Q và B | 53,41 | 59,13 | 215 | 153 |
| Hiệp phương sai logit | 37,62 | 52,97 | 194 | 144 |
| P376 (90,90) | 76,44 | 75,32 | 0 | 0 |
| Sketch 45, photo 90 | 73,64 | 75,86 | 64 | 53 |
| Sketch 90, photo 45 | 73,75 | 71,47 | 109 | 81 |
| Cả hai 45 | 67,66 | 70,22 | 163 | 103 |
| Cosine hai phân bố ở 90 | 70,87 | 68,16 | 162 | 127 |

Nhóm mạnh dùng ngưỡng số ảnh đúng vượt phân vị 95% khi lấy 200 ảnh ngẫu nhiên cùng gallery. Nhóm ngược có 51 / 91 sketch P376 mạnh nhưng FP không tìm được ảnh đúng. Giảm hệ số photo chỉ còn 31 / 72 lượt có ảnh đúng. Giảm hệ số sketch vẫn giữ được 51 / 91 lượt tương ứng với từng split, nhưng làm mAP Ext-1 giảm 2,80 [1,75, 4,04].

## Giữ nguyên cặp đầu tiên và cặp sát biên

Mỗi sketch được ghép hậu kiểm với photo đúng tốt nhất và photo sai thứ 200 theo P376. Trong nhóm FP mạnh, cosine Q và B xếp ảnh đúng trước ảnh sai của cặp này ở 52,07% / 55,90% lượt. Nhưng khi xét toàn bộ photo, cùng cosine cho ít nhất một ảnh đúng ở 215/217 và 153/161 lượt. Việc cứu thường đi kèm thay đổi các ảnh cạnh tranh, do đó không suy ra tác dụng của cơ chế trên toàn bộ thứ hạng từ cặp đã chọn. Giảm cả hai hệ số còn một nửa cho 56,22% / 39,13% cặp thuận chiều. Ở mức 1/4 là 60,37% / 49,69%.

Tỷ trọng từ đóng góp cao nhất vào tích vô hướng của hai phân bố có trung vị xấp xỉ 49% / 50% trên cặp đúng và 52% / 47% trên cặp sai ở nhóm FP mạnh. Ở nhóm P376 mạnh, số tương ứng là 81% / 71% và 28% / 28%. Đó là liên hệ quan sát trên các nhóm đã chọn theo kết quả. Cần kiểm tra khi cùng từ mạnh nhất và cùng khoảng điểm trước khi gán ý nghĩa cho sự tập trung. Không dùng các cặp này khi suy luận.

Nhánh research/direct-score-loss, chạy direct_score_loss.py trên A100-SXM4-40GB qua training-free.ipynb theo [cách chuẩn bị trước](DIRECT_GAP_RESULTS.md). Hai vector Q, B và bảng từ giữ cố định. Ước lượng hiệp phương sai trên các từ trong checkpoint. Ký hiệu 24 là 2/4 hệ số cho sketch và 4/4 cho photo. Chấm đủ mọi truy vấn theo lô độc lập 512. Thứ tự hòa seed 42. Khoảng ghép theo lớp 10.000 lần trên toàn tập, chưa hiệu chỉnh nhiều phép thử. Không dùng TU-Berlin.

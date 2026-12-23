# Những lớp gây nhầm và đặc điểm hình học của nét

Sketchy Ext‑1 phát triển, Tesla T4, `research/redraw-path-interchange` tại `e04f01ef`. [Thiết kế](shape_trace-plan.md) · [GPU](../../../experiments/ext1_pair_replay/shape_trace.py) · [Mảng](shape_trace.npz) · [CPU](../../../experiments/ext1_pair_replay/shape_trace_report.py) · [Kết quả](shape_trace.txt) · [Ghép nguồn](shape_source.txt) · [Nhóm khó](shape_retention.txt)

Đo thay đổi thứ hạng 24 đối thủ trong [phân tích cặp](paired_rivals.md) bằng ba đại lượng hình học. L là khối lượng biên theo ô, O là hướng biên toàn ảnh, J là phần hướng biên từng ô còn lại sau khi trừ phân bố theo khối lượng. Dùng góc gấp đôi để hướng đảo dấu tương đương. Một photo không có gradient được giữ với vector 0. Tâm lớp và thông tin nguồn chỉ dùng để phân tích. Đây là điểm đồng biến thứ hạng, không phải mAP.

| Tham chiếu | Cặp | L | O | J |
|---|---:|---:|---:|---:|
|Sketch|35.852|0,440|0,157|0,747|
|Photo|35.852|0,447|0,013|0,547|
|Sketch|8.749|0,162|0,113|0,320|
|Photo|8.749|0,270|0,157|0,117|

Bác bỏ giả thuyết J vượt L và O ổn định. Trên nhóm ghép chặt, thay toàn gallery ở **phần tính tham chiếu** bằng đúng 100 nguồn mỗi lớp làm J của photo tăng đến 0,191, chênh sketch trừ photo 0,128 [−0,086, 0,385]. Mức đổi theo miền chưa chắc chắn. Cả hai chỉ đo phần liên hệ có điều kiện trên tập tham chiếu.

J xếp ảnh nguồn cao hơn một ảnh cùng lớp trong 70,36% so sánh khi cân 2.499 nguồn có nhiều bản vẽ. Trên toàn bộ 14.179 truy vấn cân đều sketch, tỷ lệ là 70,08% với J và 62,21% với R. Trên 5.903 cặp cùng nguồn, phía đúng cuối trừ phía sai cả năm giảm 2,03 điểm với R và tăng 1,94 với J. Cả hai khoảng chứa 0, hiệu giữa hai thay đổi có dấu ngược dự đoán. Không kết luận R mất phân biệt nguồn khi AP sụt.

[Thiết kế ghép](shape_source-plan.md) · [Mã ghép](../../../experiments/ext1_pair_replay/shape_source_report.py) · [Thiết kế nhóm khó](shape_retention-plan.md) · [Mã nhóm khó](../../../experiments/ext1_pair_replay/shape_retention_report.py)

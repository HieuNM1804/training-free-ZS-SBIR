# P213 · Tổng số cặp đổi hạng chưa đủ để xác định xung đột

Trượt cả H1 và H2. Khi chỉ biết tổng số cặp sửa và hỏng theo sketch, cận dưới số cặp buộc đổi theo cả hai chiều bằng 0 cho cả bảy đối chứng ở 25 lớp. Điều này không chứng minh ưu tiên chung giải thích được thứ hạng. Không bác bỏ P212 vì phép kiểm tra này bỏ cả độ lớn của biên và danh tính cặp. Không dùng để sửa điểm.

Với M cặp mỗi lớp và X cặp có ưu tiên thuận, mỗi sketch có F cặp sửa, B cặp hỏng phải thỏa F ≤ X ≤ M−B. Tối thiểu hóa tổng khoảng cách tới các đoạn hoặc tổng trọng số các đoạn không chứa X. Chỉ cần xét đầu mút do các hàm khoảng cách tuyến tính từng đoạn và dùng đoạn đóng. Đã đối chiếu với vét cạn ở 2.000 bộ số nguyên ngẫu nhiên seed 42. Dùng thứ tự toàn phần KD sau phá hòa, không diễn giải đảo chiều cosine nghiêm ngặt. [Kế hoạch](plan.md) · [Số liệu](decision.json).

|Đổi biểu diễn|Số lượt thay đổi cặp|Lớp có xung đột bắt buộc|
|---|---:|---:|
|NativeQOff → CLIP|15988487973|0|
|SketchOn → Best202|7146053366|0|
|PProfile → Best202|14704062623|0|
|VisualCross → Best202|8659696903|0|
|QProfile → Best202|4487922276|0|
|CLIP → Best202|32172333375|0|
|Psham → Best202|7759826617|0|

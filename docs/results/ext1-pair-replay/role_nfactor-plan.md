# Tách từ điển và cách đối sánh

22/12/2026 · research/native-readout-factorial trên 4922e206 · Ext‑1. Đo B1 dùng toàn bộ 32.875 từ CLIP, β=30 và các phép chiếu gốc. So với N trên cùng từ điển. Dùng B1 và W₀ đã lưu làm hai ô đối chứng, mỗi ô đúng một từ điển. Nếu CI95 của tương tác (N − B1 native) − (W₀ − B1) chứa 0, không khẳng định tương tác. Đo mAP, P@100, 5.000 bootstrap cụm lớp ghép seed 42. Giữ ảnh trùng. Đây là baseline, không lựa tham số. Tham chiếu [bản gốc](../../../experiments/ext1_pair_replay/paired_rivals.py).

## Tìm phía chịu trách nhiệm trước khi đề xuất cơ chế

Đổi chéo phân bố B1 và N của truy vấn với hai cách đọc photo. Cố định một từ điển gốc CLIP cho bốn ô. Tách hai hiệu có điều kiện và so hai đường đi bằng trung bình. Chỉ coi hiệu phía photo là chính nếu vượt một nửa tổng hiệu với CI ghép dương. Đo hai độ sâu như mốc cũ. Không thay β hay biểu diễn thị giác, kiểm tra khớp hai góc đường chéo. Lưu số tổng theo lớp sau chấm.

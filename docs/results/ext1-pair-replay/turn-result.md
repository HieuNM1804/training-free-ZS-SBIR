# Loại phép quay trục chính ở 70,928 mAP

[Thiết kế khóa trước](turn-plan.md) · [mã](../../../experiments/ext1_pair_replay/turn.py) · [điểm từng truy vấn](mvp-turn.npz) · [siêu dữ liệu](mvp-turn.json) · [bootstrap](turn.txt).

Sketchy Ext‑1 phát triển, 14.179 truy vấn và 17.100 photo. Trên T4, bước tính biểu diễn ma trận sketch từ thông điệp đã lưu và chấm mất 434 giây. Phép quay đưa hướng riêng đầu của ma trận sketch về hướng toàn ảnh, giữ nguyên phổ. Điểm duy nhất là dạng toàn phương với vector photo. Không chỉnh góc hoặc ghép điểm.

| Mốc so sánh | mAP | Hiệu MVP trừ mốc | Khoảng 95% |
|---|---:|---:|---:|
| Fixed-prefix zero-data |69,159|+1,769|[+0,859, +2,686]|
| Mốc lịch sử có seen |69,389|+1,539|[−0,932, +4,112]|
| Moment gốc |71,183|−0,255|[−1,081, +0,603]|
| Toàn ảnh căn có dấu |70,196|+0,732|[+0,191, +1,264]|

P@100 đạt 78,209. Mốc 71,39 mAP chưa đạt. Đối chứng [giữ nguyên đáp ứng](anchor.txt) cho thấy phần ngoài hướng toàn ảnh hữu ích. Phép quay làm thay đổi cả đáp ứng dọc hướng ấy lẫn các tương tác bên ngoài. Từ kết quả này chưa thể gán thất bại riêng cho một thành phần. Không có bằng chứng rằng ép hướng chính trùng vector toàn ảnh giúp tăng mAP. Không thử thêm góc.

# Cùng một lần mở rộng từ vựng làm thay đổi cả tử và mẫu

18/12/2026 · Sketchy Ext‑1 phát triển · research/depiction-role-prior trên e04f01ef · Kaggle Tesla T4. [Kế hoạch](support_split-plan.md) · [GPU](../../../experiments/ext1_pair_replay/support_split.py) · [CPU](../../../experiments/ext1_pair_replay/support_split_report.py) · [Dữ liệu](support_split.npz) · [Bảng](support_split.txt)

Giữ tất cả chuỗi từ của W0 và thêm các từ đơn mới tạo ra 33.121 cột duy nhất. Chấm trực tiếp bằng CLIP đạt 75,190 mAP và 80,453 P@100. So với W0 tăng 0,602 [−4,136, 6,290]. Chuyển từ hợp sang từ điển từ đơn N chỉ làm đổi −0,089 [−0,484, 0,240] mAP.

Để kiểm tra cơ chế, viết điểm của mỗi ảnh g cho sketch q theo hai tổng. Tử là tổng exp(logit q + logit g) và mẫu là tổng exp(logit g), bỏ mẫu số chỉ phụ thuộc q. Đổi tập chỉ số cũ sang mới độc lập ở từng tổng rồi lấy trung bình hai thứ tự thay. Sử dụng cùng thang logit, mọi số đều là chênh AP trên tập phát triển. Hai trạng thái chỉ đổi một tổng có thể gây thay đổi rất lớn do phá vỡ chuẩn hóa. Không dùng hai trạng thái này như phương pháp.

| Nhóm theo từ phổ biến nhất của mỗi miền trong W0 | Tử | Mẫu | Tổng |
|---|---:|---:|---:|
| Cả 25 lớp |−5,229|+5,831|+0,602|
| 17 lớp khớp, 9.681 sketch |−14,880|+10,360|−4,520|
| 8 lớp lệch, 4.498 sketch |+15,543|−3,915|+11,628|

Trong nhóm khớp, phần tử trừ phần mẫu là −25,240 [−36,564, −13,954]. Cả hai cách thay riêng lẻ đều làm AP giảm nếu bắt đầu từ W0 ở nhóm này, từ 82,469 xuống 52,497 khi thay tử và 77,736 khi thay mẫu. Chỉ sau khi đã đổi tử thì thay mẫu mới có tác động dương. Có tương tác mạnh. Dấu hiệu phù hợp với giả thuyết từ dùng chung gây thêm nhầm lẫn, nhưng không xác định từ nào là thuộc tính, vật thể hay ngữ cảnh. Trong nhóm lệch, mỗi đóng góp có CI chứa 0. 5.000 bootstrap cụm lớp seed 42, cố định gallery.

Tính lại với phép nhân độ chính xác kép và sắp trực tiếp gây sai số trung bình tuyệt đối dưới 0,0008 điểm AP so với hai đầu chính thức và đối chứng hợp. Có lần lượt 8, 2 và 2 truy vấn vượt cận nhóm hòa của W0, N, hợp quá 4 × 10⁻⁷ theo đơn vị AP 0–1. Mức vượt lớn nhất 0,00176 điểm trên 100. Chỉ dùng phân rã như phép chẩn đoán.

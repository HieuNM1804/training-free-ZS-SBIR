# Hướng tham chiếu từ trọng số CLIP

[Kiểm tra hướng từ checkpoint](radial_axis.md) · [MVP đã loại](weight_null.md) · [Trần của hai bảng xếp hạng](weight_cross.md)

Sketchy Ext‑1 phát triển, `research/radial-patch-moment`, nền `e04f01ef`, Tesla T4. [Kế hoạch](radial_axis-plan.md) · [GPU](../../../experiments/ext1_pair_replay/radial_axis.py) · [CPU](../../../experiments/ext1_pair_replay/radial_axis_report.py) · [Dữ liệu](radial_axis.npz) · [Kết quả](radial_axis.txt)

Với ánh xạ affine gộp của block cuối W và b, hướng M lấy từ căn có dấu và chuẩn hóa moment `(768/767)WᵀW + bbᵀ`. Đối chứng I dùng ma trận đơn vị. [SITH, Gentile và cộng sự](https://arxiv.org/abs/2603.24653) phân tích ánh xạ value–output theo head. Ở đây xét moment thứ hai của phép đọc ghép dưới mô hình token đẳng hướng. Chưa có bằng chứng đây là kỳ vọng đúng của R. Tính hướng chỉ dùng checkpoint, thống kê 25 lớp chỉ dùng đánh giá.

Trừ thành phần theo M khỏi tích vô hướng chưa chuẩn hóa lại làm giảm 16,32% [11,91, 20,85] phương sai điểm trung bình trên các lớp khác, so với 3,32% ở I. Tương quan Pearson của đáp ứng M với tỷ lệ thắng trong lớp photo là +0,573 ở truy vấn sai lớp và −0,264 ở truy vấn đúng lớp. Hướng chỉ từ bbᵀ cho +0,595 và −0,013. Khoảng 95% bootstrap 25 lớp photo seed 42, 5.000 lượt. Đây là kiểm tra khả năng dự báo, chưa phải can thiệp gây ra thay đổi AP.

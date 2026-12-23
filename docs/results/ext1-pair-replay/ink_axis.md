# Đáp ứng nền trắng không đủ để dự báo dịch chung của sketch

[Kế hoạch](ink_axis-plan.md) · [GPU](../../../experiments/ext1_pair_replay/ink_axis.py) · [CPU](../../../experiments/ext1_pair_replay/ink_axis_report.py) · [Dữ liệu](ink_axis.npz) · [Thống kê](ink_axis.txt)

Sketchy Ext‑1 phát triển, Kaggle T4, nhánh `research/sketch-ink-intercept` từ `e04f01ef40504c31c564b8cfdf6853175ac83488`. Hằng từ trọng số conv1 và vị trí, tương đương về đại số với đáp ứng nền trắng. Chỉ đo sai số với mục tiêu S là trung bình toàn vector sketch loại nguồn. Khác mục tiêu U khi [tách ô phẳng](blank_path-plan.md). Giá trị 1 là sai số khi dự báo bằng 0. Không tính mAP, không dùng ảnh biến đổi.

| Hướng | Toàn bộ | Giữa lớp | Trong lớp |
|---|---:|---:|---:|
| Ô phẳng |0,920|1,023|0,749|
| Nền trắng |0,984|1,048|0,879|
| Chỉ vị trí |1,032|1,055|0,995|
| Nền trắng, biết hệ số tốt nhất |0,979|0,989|0,817|

Hệ số lý tưởng được tính riêng theo mục tiêu và metric, chỉ phục vụ chẩn đoán. Ngay cả khi biết hệ số, chỉ giải thích được 2,14% năng lượng dịch điểm toàn gallery sau trừ tâm. Không phải phần trăm mAP. Bác bỏ mô hình một hướng này. Không suy ra mọi tác động màu nền hoặc độ thưa nét đều nhỏ.

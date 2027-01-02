# Patch tốt có đi cùng nhau?

[Ứng viên gần FP](patchstudy/pair47_report.md) có thể cho AP trái ngược. Mượn [đồ thị patch, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Wang_Self-Supervised_Transformers_for_Unsupervised_Object_Discovery_Using_Normalized_Cut_CVPR_2022_paper.pdf). Với bốn patch gần FP nhất, trừ hướng FP và chuẩn hóa phần dư. Xét đủ ba cách chia 2–2. Tối đa tổng cosine nội cặp. Mỗi patch xuất hiện một lần nên thiên lệch cộng từng đỉnh triệt tiêu.

Chọn cặp gắn kết hơn, chấm trung bình cosine với photo FP. So FP, cặp kia, hai patch gần FP nhất và trung bình bốn patch.

Hậu kiểm theo AP. Hai patch tốt nhất cùng nhóm có vượt 1/3 và ghép theo vị trí? Nếu biết chọn nhóm, cận có đạt +5? Không TTA. Seed 42.

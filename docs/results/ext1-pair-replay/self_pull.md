# Góc với F có chứa đóng góp của chính hai vị trí

[Kế hoạch](self_pull-plan.md) · [T4](../../../experiments/ext1_pair_replay/self_pull.py) · [CPU](../../../experiments/ext1_pair_replay/self_pull_report.py) · [Dữ liệu](self_pull.npz) · [Tái lập](self_pull.txt)

Ext‑1 phát triển, T4, `research/head-omission-risk`, gốc `e04f01ef40504c31c564b8cfdf6853175ac83488`. Trừ hai vị trí i, j khỏi tổng, lấy cosine mỗi vị trí với cùng phần còn lại. Với 2.756 sketch có cặp thỏa cả hai cách khớp, phần tự đóng góp tương đối của phía attention cao là +0,01472 [0,01188, 0,01750]. Khớp theo góc với phần còn lại làm giảm chi phí lỗi mới thêm 1,307 [0,865, 1,811] và cải thiện chênh AP 1,275 [0,838, 1,771]. 5.000 bootstrap ghép theo 25 lớp. Giữ giả thuyết về thiên lệch của phép đo, chưa suy ra nhân quả. Tập cặp trong từng sketch thay đổi khi ghép lại. Khi chỉ chọn ô có cosine cao nhất với phần còn lại sau trừ chính nó, AP chỉ đạt 65,818. Loại cách chọn đó.

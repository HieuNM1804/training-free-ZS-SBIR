# Ảnh sai chen lên ở đâu sau khi thay hệ số MLP?

[Kế hoạch](jrank-plan.md) · [GPU](../../../experiments/ext1_pair_replay/jrank.py) · [CPU](../../../experiments/ext1_pair_replay/jrank_report.py) · [Dữ liệu](jrank.npz) · [Bootstrap](jrank.txt)

Sketchy Ext‑1 phát triển, T4, nhánh `research/sketch-gate-divergence`, nền e04f01ef40504c31c564b8cfdf6853175ac83488. Sai số tái lập AP từng sketch ở hai đầu dưới 1,87 × 10⁻⁷. Mỗi dòng dưới đây phân rã cùng −1,625 điểm mAP. Cột 1 là 1/4 ảnh đúng đứng đầu, cột 4 là 1/4 cuối.

| Nhóm | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|
| Theo vị trí trong dãy ảnh đúng mỗi hệ |−0,139|−0,294|−0,525|−0,666|
| Giữ danh tính photo, nhóm theo thứ tự ban đầu |−0,239|−0,451|−0,587|−0,348|

Hai phần cuối theo vị trí chiếm 1,191 điểm mất, nhưng giữ nguyên danh tính thì chỉ còn 0,935 điểm. Không thể kết luận nhóm ảnh khó nhất ban đầu chịu phần lớn thiệt hại. Ảnh đúng thuộc phần tư đầu ban đầu rơi trung bình 131 hạng [69, 202], có thể gồm cả đổi chỗ giữa ảnh đúng. Những lớp ảnh sai đóng góp âm nhất gồm camel −0,800, teddy_bear −0,697, chicken −0,482. Các lớp khác có thể bù lại, ví dụ horse +0,555. Đó là tổng theo lớp ứng viên sai trên cùng 14.179 truy vấn. Đây là phân tích hậu nghiệm, không chọn lớp làm heuristic. CI mAP toàn bộ [−4,601, 1,130] vẫn chứa 0.


## Khả năng dự báo giữa lớp truy vấn

[Phép kiểm tra bổ sung](../../../experiments/ext1_pair_replay/jshare_report.py) · [Kết quả](jshare.txt)

Mỗi hàng ứng với một lớp truy vấn, 24 cột ngoài đường chéo là ΔAP do từng lớp sai. Dự đoán mỗi ô bằng trung bình của 23 lớp truy vấn khác cũng coi cột đó là đối thủ. Tương quan Pearson trung bình trên 25 hàng là 0,423, dương ở 24 hàng, đúng dấu 64,83%. Chia mỗi cột cho số ảnh của lớp đó cho 0,421. Hoán vị độc lập nhãn cột ngoài đường chéo trong từng hàng 5.000 lần cho khoảng tham chiếu [−0,115, 0,097]. Đây là chẩn đoán hậu nghiệm, không phải xác nhận độc lập. Cả hiệu ứng rộng và các cặp cụ thể đều tồn tại. Ảnh camel làm giảm AP của 21/24 lớp khác, nhưng riêng truy vấn horse chiếm 58,03% phần âm do camel.


## Đối chiếu với fixed-prefix và Gram

[Phân tích tái sử dụng số liệu](../../../experiments/ext1_pair_replay/jprior_report.py) · [Kết quả](jprior.txt)

Đối với mỗi hệ, chia 1−AP theo lớp ảnh sai bằng chi phí của từng ảnh sai ở mỗi thứ hạng đúng. Đối với phép thay hệ số MLP, đo phần thay đổi bằng công thức hai đầu trong kế hoạch. Tương quan giữa chi phí của một lớp truy vấn và trung bình của 23 lớp khác cùng coi cột đó là sai đạt 0,406 cho fixed-prefix, 0,285 cho Gram. Mức giảm chi phí từ fixed-prefix sang Gram có tương quan 0,441 với chi phí fixed-prefix ở các lớp khác. Ngược lại, phần tăng chi phí của phép thay hệ số MLP có tương quan −0,228 với chi phí fixed-prefix ở lớp khác. Tín hiệu lặp đã có sẵn, danh tính các lớp gây thêm lỗi có thay đổi. Đối chứng chia cho số photo vẫn cho cùng dấu. Hệ số tương quan của chênh lệch có thể chịu ảnh hưởng do trừ chính baseline. Chưa chứng minh giảm thiên lệch gây ra mức tăng mAP. Phân tích chi phí fixed-prefix tái sử dụng thứ tự ổn định khi hòa từ rivals, khác evaluator tối đa 0,0000372 AP ở từng query. Đối chiếu Gram tái sử dụng hub. Không xếp hạng lại và không đưa nhãn vào suy luận.

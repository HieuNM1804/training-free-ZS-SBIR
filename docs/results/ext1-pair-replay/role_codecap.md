# Cận của một bảng xếp hạng chung cho mỗi mã sketch

23/12/2026 · `research/common-ranking-bound` trên `4922e206` · [Kế hoạch](role_codecap-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_codecap_report.py) · [Kết quả](role_codecap.txt). Chẩn đoán hậu nghiệm trên 14.179 sketch và 17.100 photo Ext‑1, giữ ảnh trùng. Cho phép biết nhãn để xây cận, không áp dụng cho suy luận.

| Hệ | AP chỉ tên đầu | Tối ưu chung một tên | Tối ưu chung hai tên có thứ tự |
|---|---:|---:|---:|
| B1 |58,398|80,806 đến 81,094|91,850 đến 92,018|
| Z |58,192|86,244 đến 86,478|95,702 đến 95,766|

Với một mã cố định, gọi cᵢ là số truy vấn lớp i, nᵢ là số photo lớp đó. Sắp lớp theo wᵢ=cᵢ/nᵢ giảm dần. Gọi Sᵢ là tổng precision tại những hạng của lớp i, dùng lớp i làm lớp dương. Mục tiêu của mã là tổng wᵢSᵢ. Cận dưới lấy tốt hơn của hai thứ hạng xếp trọn lớp theo w và theo c, phần còn lại đặt cuối. Cận trên viết mục tiêu bằng tổng (wⱼ−wⱼ₊₁) nhân tổng Sᵢ của j lớp đầu, với trọng số cuối tiếp theo bằng 0.

Với từng tập j lớp, đưa ảnh ngoài tập xuống cuối chỉ tăng hoặc giữ mục tiêu con. Gọi aᵢ(t) là số ảnh lớp i trong t hạng đầu. Gia số của F(t)=Σᵢ aᵢ(t)(aᵢ(t)+1)/2 bằng số ảnh cùng lớp đã thấy tính cả ảnh thứ t. Tổng Sᵢ là tổng gia số này chia t. Lấy tổng từng phần, các hệ số của F(t) đều dương. Lấp đầy lớp dài nhất rồi lớp dài kế tiếp cực đại đồng thời F(t) cho mọi t vì vector số lượng này trội theo thứ tự majorization và hàm tam giác lồi. Dùng cực đại riêng từng tập con cho cận trên. Kiểm tra duyệt hết thứ hạng trên 250 bài nhỏ. Cận không áp dụng cho phân bố đầy đủ.

Trong các cặp khác ảnh nguồn trùng tên đầu, tỷ lệ khác lớp là 28,10% B1 và 18,42% Z. Khi trùng thêm tên thứ hai, tỷ lệ còn 8,37% và 4,18%. Tỷ số hai số đếm kỳ vọng khi hoán vị tên thứ hai trong nhóm tên đầu là 14,46% và 5,59%. Nhiều nhóm chỉ có một sketch. Đây là cận trên mẫu, không dự báo gain trên tập khác.

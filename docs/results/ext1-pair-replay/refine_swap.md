# Đổi riêng xác suất đứng đầu làm đảo chiều ưu tiên giữa hai photo

18/12/2026 · Ext‑1 phát triển · research/lexical-refinement-invariance trên e04f01ef · T4. [Kế hoạch](refine_swap-plan.md) · [GPU](../../../experiments/ext1_pair_replay/refine_swap.py) · [Đầu ra](refine_swap.npz) · [CPU](../../../experiments/ext1_pair_replay/refine_swap_report.py) · [Số liệu](refine_swap.txt)

Lấy lại [cặp ghép](refine_ambiguity.md), tổng trọng số 5.287, cùng lớp, cùng ID đầu trên hai bảng từ và H lệch dưới 0,01. Giữ nguyên tổng 601 tọa độ cũ, mọi tỷ lệ trong các từ còn lại, 32.520 tọa độ bổ sung và độ dài L1. Chỉ trao đổi xác suất có điều kiện của từ đầu giữa hai photo. Mức thay tuyệt đối trung bình là 0,1092. Hệ thống truy hồi không có thông tin ghép cặp này.

Gọi i là photo có xác suất đầu thấp hơn lúc ban đầu. Tính xác suất i đứng thấp hơn đối tác nếu lớp truy vấn đúng, hoặc cao hơn nếu sai. Điểm hòa tính 1/2. Bảng đổi về tỷ lệ phần trăm từ thống kê dấu trong tệp số, bằng 50 cộng một nửa thống kê. Khi sửa thứ hạng ta muốn tránh cả hai biến cố.

| Trường hợp đo trên cùng photo i | Trước | Sau khi trao đổi |
|---|---:|---:|
| Đúng lớp, bị xếp thấp |76,58%|26,76%|
| Sai lớp, được xếp cao |59,14%|35,30%|
| Đúng lớp, bị xếp thấp, hai ID đứng đầu vẫn giữ nguyên trên W0 |76,98%|24,43%|
| Sai lớp, được xếp cao, hai ID đứng đầu vẫn giữ nguyên trên W0 |58,94%|34,15%|

Hướng thay đổi ổn định qua bootstrap 25 lớp photo 5.000 lần seed 42, giữ các truy vấn cố định. 92,83% trọng số cặp không đổi từ đứng đầu trên cả hai photo. Sai số lớn nhất khi kiểm trực tiếp tích với hai vector phản thực ở lô đầu là 2,11 × 10⁻¹⁷.

Nghịch lý nằm ở các truy vấn khác lớp nhưng cùng từ đầu trên 601 tên. Trong nhóm này, tỷ lệ i được xếp cao tăng từ 9,09% lên 88,99%. Các trường hợp này chiếm 0,117% tổng so sánh có trọng số. Tăng xác suất từ đầu một cách đồng loạt có thể làm mạnh thêm một số lỗi.

Với từ đầu w, khối lượng m của O, phân bố phần còn lại u và xác suất đầu p, đóng góp của nhóm O với sketch q là $m[p q_w+(1-p)\langle q,u\rangle]$. Đổi p làm thay đổi điểm theo $m(q_w-\langle q,u\rangle)$. Nếu w cũng là từ đầu của q trong O, đạo hàm không âm bất kể đúng hay sai lớp. Đảo chiều trong trường hợp trùng tên là hệ quả dễ dự kiến. Điều đáng đo là mức lặp của hiệu ứng cả khi hai từ đầu khác nhau. Với hai từ khác nhau và sai lớp, tỷ lệ trên thay đổi từ 59,20% xuống 35,24%.

Đây là cơ chế của thứ tự hai photo cùng lớp đã ghép. Khi hoán đổi nguyên hai điểm cùng nhãn, AP theo lớp không đổi. Thí nghiệm không xác lập mức AP có thể phục hồi và không biện minh cho việc tăng nhiệt độ hoặc ép mọi ảnh về một nhãn.

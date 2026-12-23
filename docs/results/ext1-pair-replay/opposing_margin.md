# Hạ ưu tiên một photo sai có làm hỏng quyết định đã đúng?

18/12/2026 · Sketchy Ext‑1 phát triển · research/opposing-query-margins tại e04f01ef40504c31c564b8cfdf6853175ac83488 · Tesla T4. [Kế hoạch](opposing_margin-plan.md) · [GPU](../../../experiments/ext1_pair_replay/opposing_margin.py) · [Dữ liệu](opposing_margin.npz) · [CPU](../../../experiments/ext1_pair_replay/opposing_margin_report.py) · [Kết quả](opposing_margin.txt)

**Xung đột xuất hiện thường xuyên nhưng thường tác động lên thiểu số sketch lớp đối diện.** Ước lượng 88,64% tổn thất AP gắn với một cặp ảnh có ít nhất một xung đột. Chỉ 1,67% gắn với cặp có xung đột ở hơn một nửa số sketch của lớp đối diện. Điều kiện để gọi đây là xung đột diện rộng không đạt.

## Điều kiện bắt buộc khi sửa bằng độ dài vector

Gọi $K(q,i)=z_q^\top z_i$ với [z](refine_measure.md) cố định. Sketch q lớp A có photo đúng i xếp sau photo sai j thuộc B. Đặt $d=\log K(q,j)-\log K(q,i)>0$. Nếu thay đổi độ dài từng vector một cách độc lập, gọi $b_i,b_j$ là log hệ số của các photo. Hệ số sketch triệt tiêu trong so sánh. Để sửa nghiêm ngặt cần $b_i-b_j>d$.

Lấy bất kỳ sketch r thuộc B. Nếu hiện tại nó xếp j đúng trên i với biên $0<\log K(r,j)-\log K(r,i)\le d$, mọi lựa chọn sửa chặt thứ tự của q theo cách trên sẽ làm r xếp sai chính cặp đó. Đây là hệ quả từ [biên ghép bất biến](code_inverse.md). Nó áp dụng với mọi hệ số dương dùng chung cho tất cả truy vấn. Phép đo không yêu cầu tìm hay dùng hệ số trong truy hồi.

## Độ phổ biến theo tổn thất AP

Mỗi photo sai đứng trên một photo đúng i góp $1/(m r_i)$ vào $1-AP$, m là số photo đúng, $r_i$ là hạng của i. Lấy mẫu theo trọng số này và xét mọi sketch của B khi giữ nguyên cặp i, j. Tỷ lệ dưới đây lấy mẫu cặp từ lỗi của q rồi xem r thuộc B. Mẫu không giới hạn vào các r đang đúng.

| Câu hỏi trên cặp ảnh sai thứ tự | Ước lượng | CI95 |
|---|---:|---:|
| Có ít nhất một r xung đột |88,644%|[86,728, 90,140]|
| Có hơn một nửa r xung đột |1,669%|[1,294, 2,101]|
| Một r ngẫu nhiên xung đột |6,184%|[5,651, 6,713]|
| Một r ngẫu nhiên, cân đều 100 nguồn |6,111%|[5,574, 6,644]|
| Một r ngẫu nhiên vốn xếp đúng thứ tự |95,088%|[94,260, 95,855]|

Không thể gọi 88,64% là phần mAP không thể khôi phục. Một lần đảo ngược thứ tự ở r có thể có chi phí rất nhỏ, nhiều lần sửa có thể cùng đụng vào một r, và các ảnh khác vẫn có thể đổi hạng. Cũng không thể từ 6,18% suy ra chắc chắn sửa hiệu quả vì cùng một hệ số sẽ tác động đồng thời lên rất nhiều cặp ảnh. Điều kiện chặt chỉ nói về hai ảnh và hai truy vấn.

## Tái lập

Cùng 14.179 sketch và 17.100 photo, đủ bản sao. K tính bằng tích double trên vector float32. Tổn thất AP khớp [phân rã cùng độ chính xác](event_cross.md) từng truy vấn, trung bình 21,986174 điểm. Mỗi sketch lấy hai mẫu độc lập, mỗi mẫu 512 cặp đảo theo khối lượng tổn thất, seed 42 và 43. Từng cặp được tính trên toàn bộ sketch lớp B. Chênh lớn nhất giữa hai lần lấy mẫu 0,0164 điểm phần trăm. Chỉ đếm các biên nằm cách hai đầu trên 10⁻⁵ vẫn cho 88,641% và 1,669%. Đối chứng CPU kiểm điều kiện trên các ma trận hai hàng hai cột có thứ tự ngược. Bootstrap 5.000 lượt theo 25 cụm lớp của q, seed 42, cố định gallery cùng tập r và mẫu cặp. Nhãn chỉ dùng sau khi chấm. Không huấn luyện, thay điểm hay xếp hạng lại.

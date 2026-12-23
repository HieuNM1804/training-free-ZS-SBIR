# Một tỷ lệ chung cho hai nhóm từ còn cải thiện được bao nhiêu?

18/12/2026 · `research/semantic-prior-incidence` dựa trên `4922e2062bfe5a10ca2e4fd114e44c05987736e5` · Kaggle Tesla T4 · Ext‑1 phát triển, đủ 14.179 sketch, 17.100 photo, 25 lớp. Giữ nguyên bản trùng, ảnh RGB, CLIP ViT-B/32, prompt và thang logit 100. Nhãn chỉ phục vụ tính AP và cận sau khi có hai tích. Không đưa thông tin gallery vào descriptor. [Nguồn và công thức của z](refine_measure.md) gồm positive-pair kernel từ Johnson và cộng sự, ICLR 2023. Phép tính dưới đây kiểm tra giới hạn của z.

**Cận trên 78,476 mAP@all** cho toàn bộ họ dùng chung một tỷ lệ khối lượng trên mỗi từ giữa 601 tên Open Images và 32.520 từ còn lại. Thuật toán z đã đạt 78,014. Phần còn lại tối đa khoảng 0,462 điểm trên các biểu diễn này, dưới mức tăng thêm 1,5 điểm xét trong phép chẩn đoán. Dừng thay trọng số chung. Không chấm bất kỳ cấu hình được chọn theo cận.

## Cách tính cận

Gọi $p_x$ là softmax CLIP với prior đều U. Với truy vấn $q$ cố định và photo $j$, đặt $A_j=\sum_{w\in O} p_q(w)p_j(w)$, $B_j$ tương tự cho nhóm còn lại. Đặt $C_j=\sum_{w\in O}p_j(w)$, $D_j$ cho nhóm còn lại. Bỏ hệ số dương chỉ phụ thuộc truy vấn. Với $k$ là tỷ số prior mỗi từ, thứ hạng được quyết định bởi

$$s_j(k)=\frac{k A_j+B_j}{k C_j+D_j},\qquad s'_j(k)=\frac{A_jD_j-B_jC_j}{(k C_j+D_j)^2}.$$

Vì dấu đạo hàm cố định, trên từng khoảng đóng của $[0,\infty]$ mỗi điểm nằm giữa hai giá trị đầu mút. Lấy giá trị lớn hơn cho mọi photo đúng, nhỏ hơn cho mọi photo sai, ưu tiên ảnh đúng khi hòa. Đây là nới lỏng có dùng nhãn. Việc đẩy ảnh đúng qua ảnh sai không thể giảm AP toàn danh sách. Ảnh đúng thứ i chỉ có thể lên hạng hoặc đứng yên. Với cận $H_{qi}$ cho truy vấn q và khoảng i, một tỷ lệ chung có mAP không quá $\max_i \mathrm{mean}_q H_{qi}$. Nếu được dùng tỷ lệ khác nhau theo truy vấn, cận trở thành $\mathrm{mean}_q \max_i H_{qi}$.

| Số khoảng | Chung, toàn miền | Riêng từng truy vấn, toàn miền | Riêng từng truy vấn, từ U đến z |
|---:|---:|---:|---:|
|82|78,9924|81,8552|80,5797|
|162|78,4760|81,5806|80,1827|

Cả hai đuôi đến 0 và vô hạn đều được tính. Kiểm tra cận con không vượt cận cha trên từng truy vấn. Dừng sau lần chia đôi đầu do đã loại được giả thuyết. 81,581 là cận nới lỏng dùng nhãn, không phải điểm khả thi. 5.000 lần bootstrap 25 lớp seed 42 cho khoảng [2,365, 5,023] của chênh cận riêng trừ z, không phải CI hiệu quả của thuật toán. Cận chung là phép tính trên tập cố định.

Tính hai tổng dương bằng float64 từ các xác suất U float32, nhân nhích ra ngoài 1 ± 10⁻⁹ trước khi chuyển về float32 và đẩy mỗi điểm đúng lên một bước biểu diễn. Sau khi chạy hết bộ nhớ GPU ở lần đầu, chia phép nhân thành khối 1.536 từ, không bỏ từ. Sai khác lớn nhất của mAP từng lớp tại U và z so với đánh giá chuẩn là 0,000468 điểm. 1.500 kiểm tra nhỏ gồm các thứ tự khi hòa. Cận áp dụng cho công thức toán học trên các xác suất đã tính, không bảo đảm cho mọi cách làm tròn float32 hay tái mã hóa. AP@200 chia theo số ảnh đúng lọt vào top 200, nên lập luận đơn điệu này chỉ dùng cho AP toàn danh sách.

[Kế hoạch](role_priorbound-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_priorbound.py) · [Kiểm tra CPU](../../../experiments/ext1_pair_replay/role_priorbound_report.py) · [Số liệu](role_priorbound.npz) · [Bảng](role_priorbound.txt)

## Đối chứng trước khi tính cận

Giữ U và z. N chỉ đổi tử và một hằng số riêng truy vấn, D chỉ đổi mẫu của photo. Hai đầu đọc này chỉ dùng để phân tích. Giả thuyết ban đầu cho rằng mẫu cải thiện phần lớn truy vấn khi đứng riêng đã sai. Trên Ext‑1, N đạt 70,643 và D đạt 70,953 so với U đạt 75,190. z đạt 78,014. Tương tác z − N − D + U đạt 11,607 điểm, dương ở 25/25 lớp. Đổi thứ tự áp dụng đảo dấu kết luận về hiệu quả của từng phần. Ở mAP@200, z chỉ hơn U 0,101 điểm, CI95 theo 25 lớp [−1,497, 1,608].

Hai lần gán ngẫu nhiên 601 từ vào nhóm ưu tiên với seed 42 và 43 vẫn cho tương tác dương nhưng mAP thấp hơn U. Đây là đối chứng về ý nghĩa của tương tác. Tương tác dương có thể phát sinh khi hai cách chuẩn hóa không nhất quán đều làm hỏng thứ hạng. Hai lần gán chưa đủ để ước lượng biến thiên trên mọi từ điển. Cận trên áp dụng cho hai nhóm từ thật đã cố định.

- Phân rã [kế hoạch](role_incidence-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_incidence.py) · [CPU](../../../experiments/ext1_pair_replay/role_incidence_report.py) · [dữ liệu](role_incidence.npz) · [bảng](role_incidence.txt)
- Nhóm ngẫu nhiên [kế hoạch](role_placebo-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_placebo.py) · [CPU](../../../experiments/ext1_pair_replay/role_placebo_report.py) · [dữ liệu](role_placebo.npz) · [bảng](role_placebo.txt)

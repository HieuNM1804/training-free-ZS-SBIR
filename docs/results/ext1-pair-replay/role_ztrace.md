# Các từ mang lỗi có phân biệt lớp ở một lần vẽ khác không?

22/12/2026 · `research/inversion-conditioned-text-directions`, nền `4922e206` · Ext‑1 phát triển · [Kế hoạch chọn theo lỗi](role_ztrace-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_ztrace.py) · [Kết quả](role_ztrace.npz) · [Kiểm tra CPU](../../../experiments/ext1_pair_replay/role_ztrace_report.py) · [Theo lớp và vị trí](role_ztrace.txt) · [Kế hoạch kiểm chứng](role_zblind-plan.md) · [GPU kiểm chứng](../../../experiments/ext1_pair_replay/role_zblind.py) · [Gói số liệu](role_zblind.npz) · [Mã tính đối chứng](../../../experiments/ext1_pair_replay/role_zblind_report.py) · [Bảng 25 vị trí](role_zblind.txt).

**Attention cuối làm khác biệt giữa các lượt vẽ rõ hơn, đồng thời giúp phân biệt lớp.** Tắt đồng loạt thành phần này không được ủng hộ. Các số dưới đây là chẩn đoán sau chấm. Các phép so có dùng nhãn và ảnh khác không được dùng khi truy hồi.

## Tín hiệu gắn với đúng các lần đảo hạng

Xét đủ 6.613.141.366 lần photo sai đứng trước photo đúng ở z. Với ảnh đúng ở hạng r, mỗi lần như vậy có trọng số 1/(mr) với m là số ảnh đúng. Chia trọng số cho mọi mục từ theo phần của nó trong tích z, làm riêng cho hai ảnh. Trong từng truy vấn, gọi D là phần của các ảnh đúng trừ phần của các ảnh sai trên 33.121 mục. Tổng D bằng 0. Hai phân bổ có 25,55% [22,13, 28,40] khối lượng chung, tính sau gộp trong từng truy vấn. D chỉ đo phần chênh. Dùng nó để đối chiếu logit của một ảnh với hai nhóm từ. Cộng qua truy vấn và chia tổng chi phí. Các giá trị dương nghiêng về từ của ảnh đúng, đơn vị là 100 lần cosine, không phải mAP.

| Ảnh đọc bằng cùng D | Câu drawing | Câu photo |
|---|---:|---:|
| Bản vẽ đã tạo D |−0,587|−0,718|
| Trung bình các bản vẽ khác của nguồn đó |+1,582|+1,240|
| Các bản vẽ cùng lớp nhưng khác nguồn |+2,398|+1,987|
| Trung bình 24 lớp khác |−0,319|−0,454|
| Chính photo nguồn |+4,603|+4,230|

Các số trên thuộc z cũ. Đối chứng hiện dùng [một từ điển](role_zminus.md). So sánh ghép có 14.178 truy vấn, một bản vẽ không có lượt lặp. Gallery vẫn đủ. Chênh lệch giữa lần vẽ khác và lần gốc đạt +2,169 [1,696, 2,723] và +1,958 [1,540, 2,442]. Giữa photo và lần khác đạt +3,020 [2,462, 3,631] và +2,990 [2,526, 3,509]. Cả bốn dương ở 25 lớp. Hiệu hai bước sau trừ trước là +0,851 [0,228, 1,391] và +1,033 [0,459, 1,514]. Bỏ phần đảo hạng liên quan đến nguồn trong phép đo vẫn được +0,850 và +1,031. Attention cuối chiếm khoảng 75% bước đầu, nhưng D phụ thuộc lỗi của chính lần vẽ gốc.

## Đối chứng không chọn theo lỗi

Tách 100 ID nguồn của mỗi lớp thành hai nhóm 50. Trung bình posterior photo của một nhóm tạo hướng đọc bằng các vector văn bản. Đo nhóm còn lại, đổi vai rồi gộp. So từng lớp đúng với lần lượt 24 lớp còn lại. Các chỉ số là biên trung bình Δ, phương sai giữa các lượt vẽ cùng nguồn V, tỷ lệ biên dương tính theo phần trăm. Dùng 2.500 nguồn cho trung bình và 2.499 cho V. Dùng một phép đọc cố định qua LayerNorm và phép chiếu cuối ở 25 vị trí CLS. Nhãn chỉ dùng ở phân tích hậu nghiệm. Hai ID có thể trỏ đến ảnh trùng.

| Câu và vị trí | Δ | V | Sketch % | Photo % | Δ/√V |
|---|---:|---:|---:|---:|---:|
| drawing 21 |1,447|0,307|84,29|95,41|2,609|
| drawing 22 |1,120|0,240|78,28|93,80|2,288|
| drawing 23 |4,685|2,723|96,34|99,64|2,839|
| drawing 24 |4,526|2,369|96,64|99,73|2,940|
| photo 21 |1,278|0,247|77,34|92,67|2,569|
| photo 22 |0,985|0,191|72,13|91,46|2,252|
| photo 23 |4,169|2,174|94,06|99,39|2,827|
| photo 24 |4,025|1,912|95,14|99,60|2,911|

Qua attention cuối (22 → 23), tỷ lệ biên sketch dương tăng 18,061 [11,948, 25,697] và 21,930 [14,610, 30,419] điểm. V tăng, nhưng khoảng tin cậy của thay đổi Δ/√V đều chứa 0. Bác bỏ lý do giảm toàn bộ attention cuối chỉ vì các lần vẽ khác nhau. Đây là liên hệ tại đầu đọc của z cũ. Muốn giải thích hệ một từ điển cần kiểm tra lại trực tiếp. Bootstrap 5.000 lần theo lớp, seed 42. Chỉ số trên không đo mAP.

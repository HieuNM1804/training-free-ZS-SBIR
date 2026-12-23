# Bỏ từ đứng đầu có cứu được lỗi đồng thuận sai?

22/12/2026 · Sketchy Ext‑1 phát triển · `research/lexical-counterfactual-support`, nền `4922e206`. [Ví dụ cối xay gió và cá đuối](role_zexample.md) · [Kế hoạch trước khi đo](role_zwinner-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_zwinner.py) · [Gói kết quả](role_zwinner.npz) · [Kiểm tra CPU](../../../experiments/ext1_pair_replay/role_zwinner_report.py) · [Bảng đầy đủ](role_zwinner.txt)

**Loại phương án chỉ xóa từ đứng đầu.** Từ i có tích z lớn nhất trong cặp giữa sketch và ảnh hạng 1 chiếm hơn một nửa điểm ở 96,35% ca đúng và 97,02% ca sai. Biết rằng một từ chi phối không đủ nhận ra lỗi. Nếu được biết AP trước và sau, chọn tốt hơn riêng từng truy vấn cũng chỉ tăng 1,480 mAP@all khi bỏ tích của từ này. Đây là trần thực nghiệm cho quyết định nhị phân đó trên đúng Ext‑1, không phải cận tổng thể. Khoảng bootstrap [1,098, 1,950] vẫn chứa 1,5. Tại @200, trần là +3,048. Quyết định dừng theo điểm @all đã đăng ký.

## Tách tác dụng của một tên và của các tên còn lại

Đặt K là tích z gốc. Sau khi chấm, chọn i một lần theo ảnh hạng 1 và áp dụng cùng i khi xem cả 17.100 ảnh. R là tích khi đặt zᵢ của sketch về 0. G = R/(1−pᵢ của photo) là phép bỏ i phía photo rồi tính lại tỷ lệ tương đối trong phần còn lại. Bỏ thêm i trên sketch rồi chia cho tổng còn lại chỉ thay một hằng số chung khi xếp hạng trong số thực. Không tính R bằng cách trừ hai số gần bằng nhau. Không đổi hàng nào của kết quả gốc. Các can thiệp sau chấm dùng hạng 1 chỉ phục vụ chẩn đoán.

| Can thiệp | mAP@all | P@100 | mAP@200 | P@200 | Trần tăng @all khi có nhãn |
|---|---:|---:|---:|---:|---:|
| z |78,014|80,176|81,106|80,326| |
| R từ đầu |62,187|67,612|70,313|66,544|+1,480|
| G từ đầu |70,955|74,095|75,689|73,876|+1,277|
| R từ thứ hai |76,422|79,453|80,621|79,358|+0,473|
| G từ thứ hai |77,294|79,946|80,950|80,000|+0,310|

Bỏ từ đầu khi hạng 1 sai giúp +5,376 điểm trong 3.495 truy vấn đó. Quy về đủ 14.179 sketch chỉ +1,325 [0,928, 1,813]. Bỏ từ đầu trên 10.684 truy vấn hạng 1 đúng làm mất 17,152 điểm quy về toàn tập. Tỷ lệ từ này đứng đầu theo p của sketch là 70,78% khi đúng và 62,00% khi sai. Theo cosine thô là 53,08% và 23,72%. Chỉ 0,89% truy vấn đúng có từ đó đứng ngoài top 100 của p, nên ví dụ cối xay gió là trường hợp hiếm theo tiêu chí này.

## Vì sao kết luận về phần còn lại phụ thuộc mẫu số?

G so với R phục hồi 8,767 [5,091, 12,923] điểm trên toàn tập, dương ở 24/25 lớp. Tính riêng ở truy vấn đúng hạng 1, G hơn R 11,913 [6,953, 17,675]. Ở nhóm hạng 1 sai, G kém R 0,848 [0,553, 1,202]. Đây là các nhóm do chính z chọn và không phải những can thiệp độc lập.

Trong 7.172 sketch mà ảnh đúng tốt nhất và ảnh sai tốt nhất có cùng từ đầu, chênh log hạng đúng trừ sai là −4,618 ở z, +0,924 [0,260, 1,587] ở R và −1,411 [−1,817, −1,006] ở G. Việc giữ nguyên mẫu số khi xóa phần tử ở tử làm ảnh đã dành nhiều xác suất cho nó bị phạt. Khi so các ảnh ở đúng cùng K, cùng sketch, cùng i, G = (K−c pᵢ)/(1−pᵢ) với c cố định. Do đó G không tự cung cấp bằng chứng độc lập rằng các từ còn lại gần nghĩa.

[Đối chiếu bổ sung sau khi đọc dữ liệu](../../../experiments/ext1_pair_replay/role_zbalance_report.py) · [Bảng](role_zbalance.txt). Giới hạn hai ảnh có chênh log K dưới 0,1, chênh tỷ trọng đóng góp dưới 0,05 và hai từ khác nhau chỉ còn 110 cặp ở 24 lớp. Chênh logit của hai từ trên sketch là −0,242 [−0,372, −0,123]. Trên các photo tương ứng là +2,242 [1,329, 3,054]. Kích thước tập ảnh đúng và sai khác nhau và điều kiện gần điểm gây phụ thuộc giữa các thành phần. Không suy ra phải giảm ảnh hưởng của sketch. [Phép kiểm tra trên các vị trí có hai ảnh sai kẹp sát](role_zsupport-plan.md) kiểm soát phần nào việc chỉ nhìn hạng 1.

Tesla T4, seed 42, CI95 theo 5.000 mẫu bootstrap ghép cụm 25 lớp truy vấn, gallery cố định giữ đủ ảnh trùng. Kiểm tra cùng AP và P@100 từng truy vấn với bản trước. Sai số evaluator tối đa 1,79 × 10⁻⁷. So chênh logit FP32 đọc ở batch 64 với chênh suy từ phân bố đọc ở batch 512 cho sai số dưới 10⁻⁶ ở các batch đủ. Batch cuối 35 sketch đạt tối đa 3,82 × 10⁻⁵. Đổi dung sai kiểm tra riêng batch đó thành 5 × 10⁻⁵, không đổi số liệu.

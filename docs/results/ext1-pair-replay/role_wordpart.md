# Độ nhạy với độ phủ của từ điển

18/12/2026 · `research/constrained-word-order` · nền `4922e206` · Kaggle Tesla T4 · Ext‑1 phát triển, 14.179 sketch và toàn bộ 17.100 photo. CLIP B/32 RGB đóng băng. Tách nhóm sau khi cố định điểm. Bootstrap cặp theo lớp 5.000 lần seed 42, có điều kiện trên cách chia từ. [Thí nghiệm thứ tự từ](role_spectrum.md).

Chia ngẫu nhiên mỗi bộ từ thành tám phần cân bằng với seed 42. Đặt bằng 0 tích ở các tọa độ bị bỏ, giữ nguyên các mẫu số. Chỉ thay một phía là đủ vì điểm là tích vô hướng. Trên 13.626 truy vấn của 24 lớp khớp chuỗi, bỏ nhóm chứa tên lớp đạt 49,809 so với 77,862 khi bỏ nhóm khác. Mức mất 28,054 [18,707, 37,413] gộp tác dụng của cả nhóm. Lần lượt bỏ từng nhóm khỏi thống kê vẫn mất 22,915–30,079. Lợi ích khi thay thứ tự từ trước bằng sau MLP với các mức xác suất cuối cố định còn +4,085 [1,731, 6,746] khi thiếu nhóm đó. Các phép đo này dùng nhãn sau truy hồi và chưa thử tính softmax trên từ điển thiếu.

Để cô lập một tọa độ, lấy từ có posterior lớn nhất của sketch cuối, giữ cùng chỉ số cho hai thời điểm. Tất cả AP của tám nhóm từ và mốc đầy đủ đã tái lập theo từng lớp. Bỏ riêng từ đó làm z giảm từ 78,014 xuống 66,392. Nếu bỏ phần còn lại của cùng nhóm thì còn 76,701. Tính trung bình tác động theo cả hai thứ tự xóa, từ đầu đóng góp 12,137 [7,367, 17,505] điểm, phần còn lại 1,827 [0,787, 3,039].

Khi chỉ xét 1.429 ảnh nguồn có cả hai loại bản vẽ (8.278 sketch, 21 lớp), lợi ích trực tiếp của từ đầu là +33,831 nếu trùng tên lớp và −2,345 nếu khác tên. Chênh lệch 36,175 [23,805, 48,417] dương ở 21/21 lớp. Đây là liên hệ có điều kiện, từ khác tên có thể là đồng nghĩa. Bản vẽ cũng khác nhau.

Trung bình max(AP gốc, AP bỏ từ đầu) đạt 79,258, tối đa +1,244 trên Ext‑1. Cận này chỉ loại chính sách chọn một trong hai xếp hạng cố định với mục tiêu tăng thêm 1,5 điểm so với z. Không dùng nhãn để dự đoán.

## Khi từ thực sự vắng mặt trước softmax

Chạy lại từng phần bỏ trên cùng CLIP và hai thứ tự. Giữ tỷ số prior từng từ, tính lại softmax và thứ tự các từ còn lại. Lần đầu dừng do lọc nhầm trục từ. Lần đã sửa xác minh cả hai kích thước và đối chiếu xác suất với điều kiện hóa trực tiếp, lệch tối đa 5,50 × 10⁻⁶ trên các vector kiểm tra. Hai mốc không xóa tái lập theo từng lớp.

| Đối chứng trên cùng 24 lớp | mAP@all | mAP@200 |
|---|---:|---:|
| Bỏ phần chứa tên đúng |63,467|69,112|
| Bỏ một phần khác, trung bình bảy lần |77,618|80,600|
| Chênh lệch |14,151 [9,266, 19,247]|11,489 [7,056, 16,026]|
| Lợi ích thứ tự sau MLP khi bỏ phần chứa tên |+3,472 [1,082, 6,398]|+3,227 [0,719, 6,109]|

So với xóa sau softmax, chênh lệch giảm 13,902 [8,506, 19,527] điểm. Trong z, mẫu số phía sketch chỉ nhân toàn bộ hàng điểm với cùng hệ số dương. Mẫu số phía photo có thể đổi thứ hạng. Tám lần bỏ từng nhóm khỏi thống kê cho chênh lệch từ 11,997 đến 15,168. Một nhóm chứa tới 10 tên, mỗi nhóm còn chứa nhiều từ khác. Không suy ra tác động riêng của đúng một tên. Chọn phần chứa tên theo nhãn chỉ dùng cho phân tích. Trung bình không điều kiện của tám lần bỏ trên toàn bộ 25 lớp giảm 1,555 điểm so với z đầy đủ.

- `role_wordfold` · [Kế hoạch](role_wordfold-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_wordfold.py) · [CPU](../../../experiments/ext1_pair_replay/role_wordfold_report.py) · [Bảng](role_wordfold.txt) · [Dữ liệu](role_wordfold.npz)

- `role_wordpart` · [Kế hoạch](role_wordpart-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_wordpart.py) · [CPU](../../../experiments/ext1_pair_replay/role_wordpart_report.py) · [Bảng](role_wordpart.txt) · [Dữ liệu](role_wordpart.npz)

- `role_conditioned` · [Kế hoạch](role_conditioned-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_conditioned.py) · [CPU](../../../experiments/ext1_pair_replay/role_conditioned_report.py) · [Bảng](role_conditioned.txt) · [Dữ liệu](role_conditioned.npz)

## Phần nào được khôi phục khi tính lại xác suất?

[Đối chiếu ghép theo lớp](../../../experiments/ext1_pair_replay/role_normshare_report.py) · [Bảng](role_normshare.txt). Gọi A là nhóm bị bỏ và s là tích chỉ giữ các từ ngoài A. Với cùng tỷ số prior, khi tính lại softmax ta được s / [(1 − p_q(A))(1 − p_g(A))]. Hệ số truy vấn giữ nguyên mọi thứ hạng trong số thực. Phần phụ thuộc photo có thể bù tác động của việc mất tọa độ. So sánh chỉ áp dụng cho z sau MLP. Với đầu đọc hoán vị, tác động còn gồm việc xếp lại các từ.

Trong chênh 28,054 giữa bỏ nhóm chứa tên và bỏ nhóm khác, 13,902 được khôi phục, 14,151 còn lại. Tỷ lệ giữa tổng phần khôi phục và tổng chênh lệch là 49,56% [40,39%, 57,95%]. Hiệu giữa hai phần −0,249 [−4,981, 4,522]. Trên cả 25 lớp, trung bình đều tám lần bỏ cho mỗi truy vấn, mất 2,995 điểm, khôi phục 1,440 và còn mất 1,555. Chưa xác định một cơ chế chiếm đa số ở mAP@all. Ở mAP@200 phụ, mức khôi phục trung bình thấp hơn mức còn mất 0,656 điểm [0,284, 1,069]. Các khoảng dùng cùng 5.000 mẫu bootstrap lớp, seed 42. Đây là tác động có điều kiện theo thứ tự can thiệp và cách chia từ.

[Kiểm tra giả thuyết hai tên trên một photo](role_inclusion.md) dùng role_inclusion rồi role_inclusion_report. MVP đã bị loại.

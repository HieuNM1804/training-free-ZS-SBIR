# Giữ mọi phép đo tuyến tính trên tên vẫn có thể mất 4,53 mAP

22/12/2026 · `research/dual-role-moments` nền `4922e206` · Hai T4 · Sketchy Ext‑1 phát triển. [Kế hoạch](role_moments-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/role_moments.py) · [Đối chứng](../../../experiments/ext1_pair_replay/role_moments_random.py) · [Kiểm thử](../../../experiments/ext1_pair_replay/check_role_moments.py) · [Phân tích](../../../experiments/ext1_pair_replay/role_moments_report.py) · [Bảng](role_moments.txt) · [NPZ](role_moments.npz) · [Hoán vị](role_moments_random.npz).

**Loại MVP.** Mặc dù mọi phép đo tuyến tính qua hai hệ văn bản được bảo toàn, tích vô hướng trên biểu diễn ngắn hơn gây mất mAP ở cả 25 lớp. Việc giữ thông tin của từng ảnh theo nghĩa xác định duy nhất không đảm bảo giữ hình học giữa hai ảnh.

## Cơ chế và phạm vi của mệnh đề

Với mỗi tên w lấy f(w) là cặp vector 512 chiều từ hai mẫu câu, không ghép hai posterior. Tính m và C là trung bình và hiệp phương sai của f theo μ. Mỗi ảnh giữ một phân bố p duy nhất của [z](refine_measure.md). Mã mới dùng kỳ vọng b = Eₚ f − m và toán tử chung cho cả hai vai trò.

$$ h=\sqrt{\mu_{min}}(1,C^{-1/2}b). $$

Đặt Q là cơ sở trực chuẩn của các vector thăm dò có dạng √μ nhân một hàm affine của f trên danh sách tên. Trong số thực, mã trên bằng Qᵀz đến một phép đổi cơ sở trực chuẩn. Mã được tính bằng QR double. Với x bất kỳ, logit của tên theo một vai trò là một hàm tuyến tính của f nên kỳ vọng của nó dưới p được giữ chính xác.

Nếu một toán tử ghép M trên không gian tên thỏa ‖M‖₂ ≤ 1, Mv=v cho mọi thăm dò phía photo và Mᵀu=u cho mọi thăm dò phía sketch, thì M và Mᵀ cố định từng vector ở cả hai phía. Chẳng hạn với Mv=v, ta có vᵀMᵀv=‖v‖² và ‖Mᵀv‖≤‖v‖, nên Mᵀv=v. Vậy hạng tối thiểu là số chiều hợp tuyến tính hai hệ. Khi đạt hạng này, ảnh của M chính là hợp tuyến tính và M phải triệt tiêu phần bù trực giao bởi Mᵀ cũng cố định hợp đó. Do đó M=QQᵀ. Điều kiện hạng này chỉ dành cho các phép ghép song tuyến tính bảo toàn tất cả các thăm dò, không phải cận dưới cho mọi mã CLIP.

Trên dữ liệu text đúng cặp, hai hệ đã trừ trung bình có tổng hạng 1.024 với cosine góc chính từ 0,1705 tới 0,9947. Thêm hằng số được 1.025 chiều. Tính theo float32, kích thước chỉ mục giảm 32,31 lần so z, nhưng thời gian tạo mã có thêm phép chiếu qua 33.121 tên. Nếu bỏ ràng buộc ‖M‖, với cơ sở trực chuẩn U, V của hai hệ bỏ hằng, V(UᵀV)⁻¹Uᵀ chỉ cần hạng 512 nhưng khuếch đại tới 5,87 lần, tăng lên 5.794 lần ở đối chứng hoán vị. Không dùng toán tử đó để chấm điểm.

Kỳ vọng của riêng vai trò đã sử dụng cũng đủ xác định x trong số thực. Hàm log phân hoạch của p có Hessian bằng hiệp phương sai các vector tên, nhân bình phương thang logit. Ma trận tâm đủ hạng và p dương nên Hessian xác định dương, ánh xạ từ x sang kỳ vọng là đơn ánh. Mệnh đề lý thuyết này không xác nhận khôi phục ổn định từ số dấu phẩy động. Phép làm trắng kỳ vọng liên hệ trực tiếp [Fisher kernel](https://proceedings.neurips.cc/paper_files/paper/1998/file/db1915052d15f7815c8b88e879465a1e-Paper.pdf) và việc giải mã concept có tiền lệ ở [CBM-zero](https://proceedings.mlr.press/v280/wang25b.html). Chưa xác nhận tính mới độc lập của định lý đại số hoặc kernel.

## Kết quả

| Biểu diễn | mAP@all | P@100 | mAP@200 | Thắng nguồn (%) |
|---|---:|---:|---:|---:|
| z |78,014|80,176|81,106|54,926|
| Mã 1.025 chiều |73,485|78,009|79,135|53,469|
| Phá cặp vai trò cùng prior |73,718|78,123|79,211|53,429|

MVP trừ z bằng −4,528 [−6,764, −2,709] và −1,970 [−4,484, −0,166] theo hai độ sâu. So đối chứng hoán vị seed 42 là −0,233 [−0,757, 0,254] ở @all. Khoảng cực trị mAP khi thay toàn bộ cách phá hòa là [73,474, 73,497]. Giữ trung bình 51,40% năng lượng sau trừ hằng ở sketch và 36,77% ở photo. Sai số phục hồi trung bình đáp ứng từ mã double dưới 7,4 × 10⁻⁹ trên các phép kiểm tra. Chấm từng mô tả float32 với evaluator gốc, sai khác các hàng đối chiếu dưới 3 × 10⁻⁷. Không dùng nhãn, ảnh seen, ảnh thêm hoặc gallery để tạo mã.

## Ảnh nào chịu trách nhiệm cho mất AP?

[Thiết kế sau thất bại](role_crossmass-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_crossmass.py) · [CPU](../../../experiments/ext1_pair_replay/role_crossmass_report.py) · [Bảng](role_crossmass.txt) · [NPZ](role_crossmass.npz) · [Đối chứng](role_crossmass_random.npz).

Gọi Z=aᵀb là điểm z, H=aᵀPb là điểm nén với P=QQᵀ. Tách H thành D phần đường chéo trùng tên và O phần còn lại. Do a,b không âm, 0≤D≤Z, mọi H>Z buộc có O dương. Chỉ dùng D và O để phân tích. Phân bổ thay đổi AP trên hai thứ hạng theo [cùng số lượng ảnh đúng đã tìm thấy](radial_crossing.md), không lập bảng xếp hạng mới.

- Các ảnh sai vượt lên gây mất 5,569 mAP và các ảnh sai tụt xuống giúp lấy lại 1,041. Trong mức mất ròng 4,528, phần gắn với ảnh sai tăng điểm là **4,510** [3,121, 6,173], dương ở cả 25 lớp.
- Phần mất ròng gắn đồng thời với H>Z qua thang evaluator và O>D là **4,496** [3,114, 6,146]. Trong toàn bộ phần mất trước khi bù trừ, 89,81% gắn với O>D. Ở photo âm cùng lớp gần nhất theo log Z, tỷ lệ đã là 86,00%, chênh 3,82 [2,97, 4,87] điểm phần trăm. Ghép sau khi quan sát lỗi không chứng minh quan hệ nhân quả.
- Ảnh sai có H âm đóng góp ròng −0,010 điểm. Ở đối chứng phá cặp, mất ròng 4,295 và phần có H>Z là 4,259. Như vậy chưa thể quy lỗi riêng cho sự tương ứng hai bộ câu.

Cả 14.179 sketch và 17.100 photo đều tham gia. Mọi bản trùng giữ nguyên. Bootstrap ghép 25 lớp 5.000 lần seed 42, giữ gallery cố định. Không thêm nhánh tên, không đổi thang để cứu ứng viên.

# Nét vẽ nào làm CLIP đổi thứ tự hai photo?

18/12/2026 · `research/word-conditional-patch-response` · e04f01ef · Sketchy Ext‑1 phát triển · Kaggle T4 · [Kế hoạch](role_holdout-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_holdout.py) · [Số liệu](role_holdout.txt)

Giữ nguyên ảnh RGB, tiền xử lý chuẩn của CLIP, trọng số và tất cả bản trùng. Chỉ sau khi xếp hạng độc lập mới dùng nhãn và quan hệ cùng ảnh nguồn để chẩn đoán. Không có truy vấn nào được ghép với bản vẽ khác khi suy luận. Các khoảng 95% lấy mẫu lại 25 lớp theo cặp 5.000 lần với seed 42.

## Khả năng sửa lỗi của một từ

Mỗi ảnh sai đứng trước ảnh đúng ở hạng r đóng góp 1/(mr) vào 1−AP, với m là số ảnh đúng. Từ chi phối một cặp nếu đóng góp hơn một nửa tích vô hướng z. [Đối chứng patch](role_tilt.md) và [cận trên cho từ đứng đầu](role_ceiling.md) bác bỏ giả thuyết đơn giản. Mở rộng ra cả 33.121 từ, [phân rã tổn thất](role_winner_v2.txt) cho 25,79% không bên nào có từ chi phối, 11,39% chỉ ảnh đúng có, 29,78% chỉ ảnh sai có, 30,20% hai từ khác nhau và 2,83% cùng một từ. Dù sửa hoàn hảo trường hợp cuối, nếu bảo toàn các đảo hạng còn lại, cận tăng chỉ **0,506 mAP** [0,260, 0,822]. Số liệu `role_winner` đầu tiên vô hiệu do scatter tạo vô cực. Bản v2 đã kiểm tra trên CPU và đối chiếu các tổng theo lớp.

[Đối chứng sát biên](role_sides.txt) bao phủ 24,08% tổn thất nên không ngoại suy. Trong nhóm hai từ khác nhau, [tất cả các đảo hạng](role_allpairs.txt) cho thấy phía sketch lấn át lựa chọn đúng của photo ở 44,30% tổn thất nhóm, chiều ngược lại 19,56%, chênh 24,74 [13,71, 33,35] điểm phần trăm. [Phân rã log](role_origin.txt) trên toàn bộ cho thấy thiên lệch CLS cố định gần 0,0015 [−0,116, 0,123]. Các phần này là đại lượng mô tả có điều kiện trên lỗi.

## Một bản vẽ mới của đúng ảnh nguồn có mắc lỗi tương tự?

Giữ cặp (p đúng, n sai) và trọng số của truy vấn q gốc, đo Dᵢ là trung bình có trọng số của log K(i,p)−log K(i,n). Với từng photo g, đặt πᵢ(w) = zᵢ(w) z_g(w) / K(i,g). Khi thay bản vẽ, thay đổi log K bằng kỳ vọng theo π_q của log(zᵢ/z_q) cộng KL(π_q ∥ πᵢ). Đại lượng thứ nhất giữ cố định các từ và trọng số ban đầu trên từng photo. Sai số mẫu lớn nhất 0,000050.

| Truy vấn dùng để đo lại cùng cặp | D trung bình | CI 95% |
|---|---:|---:|
| q dùng để chọn lỗi |−0,721|[−0,757, −0,682]|
| Bản khác cùng nguồn |+1,659|[1,242, 2,158]|
| Bản khác nguồn cùng lớp, cân đều nguồn |+2,558|[1,962, 3,204]|

Bao phủ 99,970% tổn thất, loại một truy vấn thiếu bản đối chứng khỏi phép đo. Cặp được chọn vì q xếp sai nên không quy việc D đổi dấu cho tác dụng của một phương pháp. Hai đối chứng đều độc lập với việc chọn bản vẽ q. Chênh cùng trừ khác nguồn bằng **−0,899** [−1,188, −0,654], âm ở 25/25 lớp. Phần giữ trọng số từ là −0,829 [−1,135, −0,563], phần KL là −0,070 [−0,136, +0,002]. Độ khó chung theo nguồn hiện diện ngay cả khi giữ nguyên trọng số từ. Đây chưa phải bằng chứng về cơ chế bên trong CLIP.

Các truy vấn có D trung bình vẫn âm ở bản cùng nguồn chiếm 18,21% tổn thất, so với 7,31% khi thay bằng nguồn khác. Đây là tỷ trọng theo truy vấn. Không thể suy ra rằng 82% cặp sai được sửa hay suy ra số điểm mAP có thể tăng. Muốn định vị nguyên nhân ở CLIP phải kiểm tra trên cả các truy vấn xếp đúng, tách đóng góp của các khối mạng và can thiệp trên từng ảnh.

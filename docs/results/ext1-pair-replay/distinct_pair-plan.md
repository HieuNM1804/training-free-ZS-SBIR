# Thay từ ẩn đơn bằng một tập hai tên khác nhau

18/12/2026 · Ext‑1 phát triển · research/distinct-latent-events trên e04f01ef40504c31c564b8cfdf6853175ac83488 · T4. [Điều kiện thử đã đạt](event_pair.txt) ở cả hai đích. Cặp cùng lớp đủ đối chứng kẹp chiếm 59,56% theo trung bình truy vấn, thắng 56,66% [50,85, 62,34]. Với ảnh nguồn, bao phủ 97,69% truy vấn, thắng 54,33% [53,17, 55,59]. Chưa biết quan hệ cục bộ có đủ mạnh để thay cả cách đọc. [Phân tích bốn tích](code_dominance.md) cho thấy một tên chi phối thường đi kèm mất tín hiệu ghép.

## Cơ chế duy nhất

Bảng 33.121 tên và p, μ đã khóa từ z. Đổi biến ẩn thành tập hai ID khác nhau. Đây là [k-DPP đường chéo, Kulesza và Taskar, ICML 2011](https://icml.cc/2011/papers/611_icmlpaper.pdf) với kích thước nhỏ nhất loại được việc xác nhận hai lần bởi cùng từ. Dùng [positive-pair kernel](https://arxiv.org/pdf/2210.01883#page=19) cho biến ẩn này với cùng [CLIP](https://proceedings.mlr.press/v139/radford21a.html). Không thêm điểm z vào kết quả.

$$A_x=1-\sum_i p_x(i)^2,\quad P_x(\{i,j\})=2p_x(i)p_x(j)/A_x,\quad i<j.$$
$$F_x(\{i,j\})=2z_x(i)z_x(j)/A_x,\qquad S(q,g)=\sqrt{F_q^\top F_g}.$$
$$F_q^\top F_g=2((z_q^\top z_g)^2-(z_q^2)^\top(z_g^2))/(A_q A_g).$$

F là posterior trên tập chia căn prior tương ứng và nhân một hằng số chung. Khi cho phép lặp (tích tensor có thứ tự), cùng phép căn đưa điểm về đúng tích z cũ. Vì vậy đối chứng này đo trực tiếp tác động của cấm trùng ID. Hai tích ở dòng cuối là cách triển khai một tích vô hướng trên tập, không chứa hai nhánh trích xuất hay hệ số ghép. Từng ảnh độc lập. Không đụng tới ảnh trùng. Cấm hai ID trùng không đồng nghĩa hai khái niệm khác nhau.

Lấy căn cố định để đọc xác suất theo đơn vị một lần trùng. Phép này đơn điệu, giữ thang [0,1] và cho đối chứng lặp trở về đúng z. Xác minh thứ tự với chính tích F trong double, cận AP do hòa trên evaluator gốc, và khớp với tính trực tiếp mọi cặp trên bảng toy. Không thay evaluator, không quét kích thước tập hay tham số khác.

Chấm đủ 14.179 × 17.100 trên Ext‑1. Cân truy vấn cho mAP, cân nguồn cho tỷ lệ thắng qua 99 đối thủ. CI ghép 25 lớp, 5.000 bootstrap seed 42. Cần đạt 75, hơn B1 × W0 ít nhất 1,5 với CI dương, hơn z qua CI dương để giữ thay thế. Cần hơn z có CI dương trên tỷ lệ thắng nguồn để kết luận về tìm nguồn. Không đạt mAP thì loại, không bổ sung nhánh hay dò tham số.

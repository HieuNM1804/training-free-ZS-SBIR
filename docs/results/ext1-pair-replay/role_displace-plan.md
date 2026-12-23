# Giữ quan hệ giữa patch nhận thêm và patch bị giảm attention

19/12/2026 · MVP độc lập thay cách gộp của R, `research/attention-displacement` trên `4922e206` · T4 · chỉ Sketchy Ext‑1 phát triển. Chưa có điểm cho phương pháp tại thời điểm lập kế hoạch.

## Cơ sở và điều kiện bác bỏ

- Ở [đầu đọc cuối](role_readspread.txt), so với photo cùng nguồn, sketch có độ phân tán token nhỏ hơn nhưng năng lượng logit theo hướng đọc lớn hơn. Thu hẹp chênh bằng sửa độ lớn riêng lẻ có thể làm chọn vị trí sai hơn. [Can thiệp giữ hướng](role_energyclamp.txt) không giảm chênh AP giữa các sketch cùng nguồn. [Đảo dấu đầu vào](role_entrysignal.txt) cũng chưa biện minh cho khôi phục độ dài. Hai lối sửa vô hướng dừng tại đây.
- [Hoán vị giữa head](role_crossindex.md) cho thấy liên kết tại từng ảnh hữu ích cho mAP theo lớp. Khi định vị từng patch chỉ bằng thông điệp $a_{hi}v_{hi}$, mọi thành phần đồng nhất trên ảnh vẫn được nhân với attention thay đổi theo vị trí. Có thể đo nhầm **thay đổi về nơi đọc** thành **thay đổi về nội dung** ngay khi value không đổi. Việc [trừ trung bình toàn ảnh](role_carrier.md) đã giảm 1,639 mAP. Vì thế phải kiểm tra thêm giả thuyết mạnh hơn là những nội dung tương phản với nhau trong cùng quyết định chú ý mang thông tin bị mất sau khi lấy riêng trung bình.
- Trên đầu vào và CLIP cố định, hai cách giải thích việc dời attention có thể cho cùng chênh vector toàn cục. Có thể tách giá trị của quan hệ giữa hai địa chỉ bằng so sánh giữ nguyên tổng này. Phép thử chỉ đáng giữ nếu vượt mốc R và các đối chứng trực tiếp, không thêm thành phần global để cứu.

## Một nguyên lý

Với n = 49, attention $a^h$ từ fixed-prefix, value $v^h$ ở block cuối và tham chiếu không ưu tiên địa chỉ $u_i=1/n$, định nghĩa lượng chuyển từ j tới i của head h và thông điệp tương ứng

$$
b^h=(a^h-u)_+,\quad c^h=(u-a^h)_+,\quad T_h=\sum_i b_i^h,
$$
$$
\pi^h_{ij}=b_i^h c_j^h/T_h,\qquad
z_{ij}=\sum_h W_h\pi^h_{ij}(v_i^h-v_j^h),
$$
$$
M=\sum_{i,j}\frac{z_{ij}z_{ij}^\top}{\|z_{ij}\|},\qquad
f=\operatorname{normalize}(\operatorname{sign}(M)\odot\sqrt{|M|}).
$$

Quy ước hạng 0 bằng 0. Ghép kênh rồi nhân toán tử tuyến tính W như R. Khối lượng còn ở ô cũ là min(a,u), không sinh hiệu value. Trong mọi bảng vận chuyển từ u đến a, khối lượng tối đa giữ tại chỗ là tổng min này. Trong các nghiệm giữ nhiều nhất, bảng phần di chuyển entropy lớn nhất chính là tích hai phân bố dư được nhân tổng. Không huấn luyện, không chọn siêu tham số. Thích nghi cách đọc [R](radial.md) từ điểm sang cặp trong một ảnh. Ở trạng thái value không đổi toàn bộ head đó cho 0. Phép cộng hằng vào mọi value trong một head không thay đổi biểu diễn. Dùng đúng một tích vô hướng để xếp hạng, không đặt tương ứng tọa độ giữa hai ảnh.

Đối chứng chính dùng $\pi^h_{ij}=a_i^h/n$, tức vị trí ban đầu và sau độc lập. Cả hai cho cùng $\sum_{ij}z_{ij}=\sum_{h,i}W_h(a_i^h-u_i)v_i^h$. Khi gộp j trước tính moment ở đối chứng độc lập, kết quả chính xác là D đã chấm từ trước. Giữ cùng R, C/R, fixed-prefix không dữ liệu và mốc lịch sử riêng. Kiểm tra tổng vector, đồng nhất thức với D, tính bất biến khi đổi gốc và hai biên trên tensor giả. So float32 với double và kiểm tra pipeline evaluator. Chi phí trực tiếp O(n²) cặp và 131.328 số trong vector tam giác trên sau gộp, có thể tính mỗi nhóm ảnh lần lượt. Thời gian cao hơn R.

## Tiền lệ và tính mới cần kiểm tra

Ba nguồn trực tiếp là [phân rã CLIP theo head và patch](https://arxiv.org/abs/2310.05916), [maximal coupling với phần dư độc lập](https://proceedings.mlr.press/v130/wang21d/wang21d.pdf) và [bilinear pooling](https://openaccess.thecvf.com/content_iccv_2015/html/Lin_Bilinear_CNN_Models_ICCV_2015_paper.html). Từng thành phần đều có tiền lệ. [Differential Transformer](https://arxiv.org/abs/2410.05258) lấy hiệu hai phân phối attention. [Linear Differential Vision Transformer](https://arxiv.org/abs/2511.00833) huấn luyện hai nhánh token đối lập. [TraceCLIP](https://arxiv.org/abs/2607.26107) truy vết nội dung ghi theo từng patch để phân đoạn. Điều cần đánh giá ở đây là phần thay đổi attention giữa hai vị trí có cùng tổng thông điệp nhưng quan hệ vị trí khác nhau, giữ từng cặp qua nhiều head trước khi tính moment cho truy hồi xuyên miền. Chưa xác nhận độc quyền về tính mới.

Chấm đúng một ứng viên và đối chứng độc lập. Dùng 14.179 sketch, 17.100 photo nguyên vẹn. Đòi ≥71,39 mAP@all, tăng qua CI95 so R, CR và đối chứng độc lập, cải thiện có ý nghĩa thực tế so với R theo yêu cầu bước nhảy lớn, cùng dấu so R ở mAP@200. Nếu chỉ nhích vài phần mười điểm thì loại. Bootstrap 25 lớp ghép cặp 5.000 lần seed 42. Không dùng ghép ảnh nguồn để chọn phương pháp, không điều chỉnh công thức hoặc hệ số sau khi chấm.

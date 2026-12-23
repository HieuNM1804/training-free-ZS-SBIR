# Lỗi xếp hạng hai chiều giới hạn khả năng sửa bằng ưu tiên cố định cho từng photo

18/12/2026 · research/within-source-tradeoff · 4922e206 · T4 · Sketchy Ext‑1 phát triển · [Kế hoạch](role_biflip-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_biflip.py) · [Kiểm tra](../../../experiments/ext1_pair_replay/role_biflip_report.py) · [Bảng thô](role_biflip.txt) · [Dữ liệu](role_biflip.npz)

Xét hai photo khác lớp p và n. Nếu sketch thuộc lớp p xếp n cao hơn p, muốn sửa cần ưu tiên p hơn n. Nếu một sketch thuộc lớp n cũng xếp sai chính cặp này thì cần ưu tiên ngược lại. Với điểm f_q(s(q,p)) + b(p), f_q tăng nghiêm và b cố định qua mọi sketch, ít nhất một chiều sai nghiêm vẫn còn. Điều này cũng áp dụng cho nhân hệ số dương trên điểm dương qua log.

## Cận mất AP

Có m positive, k negative đứng trước p ban đầu. Nếu l trong k lỗi ấy vẫn còn sau sửa, phần mất AP ở p ít nhất l/[m(m+k)]. Thật vậy, hạng mới có j positive và d negative ở trên hoặc bằng vị trí p, với j ≤ m và d ≥ l. Phần mất d/[m(j+d)] ≥ l/[m(m+l)] ≥ l/[m(m+k)]. Gán mỗi lỗi nghiêm ban đầu trọng số 1/[m(m+k)]. Với mỗi cặp photo, cộng trọng số theo từng chiều rồi lấy số nhỏ hơn. Tổng trên mọi cặp chia số sketch là cận dưới. Giữ toàn bộ bản trùng. Chỉ áp dụng cho ưu tiên độc lập truy vấn trên thứ tự đầu vào đã đo.

## Kết quả và giới hạn

Với z, cận dưới của phần mất mAP sau hiệu chỉnh là 2,782 điểm. Cận này không dự báo mức tăng thực hiện được. Hai cách cộng cho cùng kết quả. Trên 25 lần bỏ từng lớp truy vấn, giữ gallery, giá trị dao động 2,482–2,789. Dùng [kế hoạch kiểm tra](role_biflip_loo-plan.md), [mã GPU](../../../experiments/ext1_pair_replay/role_biflip_loo.py), [CPU](../../../experiments/ext1_pair_replay/role_biflip_loo_report.py), [bảng](role_biflip_loo.txt) và [dữ liệu](role_biflip_loo.npz). Các khoảng percentile thô bị lệch thấp vì nhiều cặp mất ít nhất một lớp khi lấy mẫu lại. Không dùng chúng làm CI cho min. Khoảng bỏ lớp chỉ đo độ nhạy.

## Cùng một cặp photo khi đổi đầu đọc

Với z, phần lỗi mà R cũng sai nghiêm trên cả hai chiều góp 1,047 điểm trong cận. Phần mà R đúng nghiêm trên cả hai chiều góp 0,951. Phần còn lại 0,784 gồm các trường hợp hỗn hợp hoặc hòa. Hiệu hai phần đầu khi bỏ từng lớp chạy từ −0,023 tới +0,192. Cả hai đều dưới ngưỡng 1,5 và chưa có bằng chứng vững rằng một phần lớn hơn. Kết quả ngăn việc quy toàn bộ lỗi cho phép đọc từ hoặc cho backbone. Chưa giải thích được nguồn gốc thị giác của các lỗi lặp.

Phép đo bổ sung cho đổi đầu đọc dùng F(k) trong kế hoạch. Trên hai thứ tự đầy đủ, cộng có dấu các đảo theo độ dốc dây cung khớp chênh AP. Khi xét mâu thuẫn chỉ tính các đảo có hai điểm phân biệt nghiêm cả trước lẫn sau. Có thể còn phần nhỏ do hòa. Phần tăng mâu thuẫn hai chiều là 0,555 cho R → z, 0,307 cho W₀ → z và 0 cho h → z. Đây là khối lượng theo một quy tắc phân bổ, không quy thành hiệu quả nhân quả. Đã duyệt 2.651.404 cặp hoán vị có từ 2 đến 6 ảnh để kiểm tra công thức.

# Quan hệ giữa cặp ô và các hướng vuông góc

Phân tích tiếp trên Ext‑1 sau khi kiểm tra [phân rã hạng một](direction-protocol.md). Không triển khai thêm phương pháp hay tính mAP mới. Hai GPU tính hai cách tổng hợp độc lập. Dùng tất cả truy vấn, toàn bộ gallery gồm các bản trùng. Mọi phép tính có nhãn thực hiện sau khi có điểm gốc.

## Quy về từng cặp ô

Dùng lại $M,u,p,g$ đã định nghĩa, $m_i$ là hàng thứ i, $c=Mg$. Đồng nhất thức Lagrange cho

$$
g^\top Rg=\|c\|^2-(p^\top c)^2=\sum_{i<j}(p_i c_j-p_j c_i)^2,\qquad t_{ij}=\|p_i m_j-p_j m_i\|^2.
$$

Với từng sketch có 1.176 cặp. $t_{ij}$ đo kích thước vector của cặp. Tổng t bằng trace của R. Nếu mọi hướng photo vuông góc với u là đẳng hướng có điều kiện theo cosine, đóng góp kỳ vọng của cặp tỷ lệ với t. Hai cặp có cùng t vẫn có thể khác nhau về độ phù hợp với một photo. Kiểm tra mức vượt trội so với lượng phân bổ tỷ lệ t trong **chính sketch**.

## Hai cách lấy chênh lệch

1. Đúng trừ sai nội suy trên chính 4.570.801 cặp khớp cùng cosine phía sketch. Dùng lại [giao thức](support-protocol.md) và kiểm tra tổng R theo từng truy vấn.
2. Đúng trừ sai trên toàn bộ các cặp đảo ở fixed-prefix, nhân từng cặp với đúng chi phí mất AP $1/(P r_j)$ của [phân rã theo hạng](burden.md). Tổng trọng số là 1 trừ AP. Không chia lại cho số cặp. Số dương cho biết đóng góp có xu hướng kéo ảnh đúng về trước. Đây là chênh lệch điểm có trọng số, không phải thay đổi AP.

Với mỗi tập cặp ô A, ghi $D_A$ là tổng chênh lệch. Đo chênh lệch đã trừ kỳ vọng là $D_A - (t_A/t) D$ với D và t là tổng tương ứng trên mọi cặp. Số 0 không xác nhận giả thuyết đẳng hướng. Phép trừ chỉ loại mức chung tỷ lệ với độ lớn của vector cặp.

## Phép thử định trước

Đối chiếu ba nhóm theo từng cách lấy chênh lệch. Nhóm thứ nhất gồm hai ô có nét. Nhóm thứ hai có một ô có nét và một ô phẳng. Nhóm thứ ba chung cạnh ngang hoặc dọc trên lưới 7 × 7. Nhóm thứ ba có thể chồng với hai nhóm đầu. Định nghĩa ô có nét giữ nguyên từ [phân tích trước](support-ink-protocol.md). Báo cả nhóm hai ô phẳng và nhóm không chung cạnh để kiểm tra tổng.

Dùng 50.000 bootstrap 25 lớp, seed 42, Bonferroni cho sáu phép thử. Cân bằng theo nguồn rồi lớp khi so các cặp khớp cùng cosine. Dùng đúng trọng số từng truy vấn khi phân tích chi phí AP. Chỉ giữ một chỉ dẫn về vị trí để nghiên cứu tiếp nếu cả hai khoảng cùng dấu và cùng loại 0. Nếu đảo dấu, dừng suy diễn theo vị trí đó. Không xem mask nét hay lưới là nhãn phần vật thể. Không dùng các nhóm để thay đổi thứ hạng.

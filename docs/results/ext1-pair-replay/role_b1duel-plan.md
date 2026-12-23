# Vì sao quan hệ đúng trên hai tên bị đảo khi lấy cả 601?

22/12/2026 · `research/b1-risk-weighted-witness` · Nền `4922e206` · [Kết quả 8 trường hợp](role_b1risk.txt). Nhóm 111 chiếm 17,374 điểm mAP mất của B1 và 10,679 của W₀. Giữ nguyên đầu đọc, gallery, 4 phần nguồn, 601 tên và mọi quy tắc phân bổ đã ghi trong [đăng ký](role_b1risk-plan.md).

Đặt Δr = r(a)−r(b), với a là photo đúng, b là photo sai đứng trên nó. p là phân bố sketch. Trong nhóm 111, cặp tên i,j được ưu tiên lần lượt bởi a,b còn pᵢ>pⱼ. Dùng trực tiếp đáp ứng tuyến tính A g của B1 hoặc xác suất W₀. Điểm trước một hệ số dương cố định theo hàng là

$$K+C+M=p^TΔr,\quad K=(p_i-p_j)(Δr_i-Δr_j)/2,\quad C=(p_i+p_j)(Δr_i+Δr_j)/2,\quad M=Σ_{k≠i,j}p_k Δr_k.$$

K dương trong nhóm 111. C đo mức chung của cặp tên, có thể do khối lượng cạnh tranh trong softmax ở W₀. M là đóng góp của các tên khác. Đếm trường hợp C một mình đủ lật dấu K, M một mình đủ, cả hai đều đủ, hoặc cần cả hai. Chia đều hai trường hợp tương tác khi tính trung bình tác dụng qua hai thứ tự cộng. Ghi riêng đảo thứ tự chỉ do làm tròn hoặc hòa khi K+C+M≥0. Kiểm tra dự báo M chi phối khi chênh M riêng trừ C riêng dương qua CI95 ở cả B1 và W₀. Trong trường hợp chỉ M đủ, đo tỷ trọng khi có ít nhất một tên ngoài cặp có đóng góp âm đủ để lật dấu ngay cả khi giữ C. Không gọi tên đó sai về ngữ nghĩa nếu chưa có căn cứ. Kiểm tra phân bổ AP phí và các đẳng thức với độ chính xác double.

Để đo từng bộ ba mà không lưu hơn 159 tỷ bộ, lấy mẫu chỉ sau khi tính thứ hạng và AP, seed 42. Với mỗi sketch, rút 512 bộ ba độc lập có hoàn lại. Chọn vị trí ảnh đúng với xác suất tỷ lệ số ảnh sai đứng trên chia cho hạng, chọn đều một trong các ảnh sai đó và một phần đo hợp lệ. Mỗi mẫu nhận (1−AP)/512. Khi AP=1 không có bộ ba nào nhận trọng số. Trung bình là ước lượng không chệch theo xác suất mẫu của phần mất AP trong từng nhóm. Đối chiếu ước lượng 111 với tổng chính xác đã lưu. Báo cận Hoeffding hai phía mức 95% cho từng số toàn tập và CI95 ghép 25 cụm lớp truy vấn, 5.000 lượt seed 42. Không dùng lấy mẫu để suy luận hay chấm mAP.

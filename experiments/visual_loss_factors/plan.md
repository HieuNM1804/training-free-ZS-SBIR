# P167 · Vì sao một dương thua một âm khi mẫu số truy vấn đã cố định?

Khóa 2026-12-25T17:35:31.886087. Chẩn đoán trên đúng mảng cosine P166 của Ext‑1. Không chạy encoder lần nữa. Nguồn gợi ý gồm P125, P129, P161 và StyleMeUp. Đổi sketch cùng nguồn không cô lập được phong cách vì nội dung người vẽ chọn cũng thay đổi.

Với m=s(q,p)−s(q,n), thay q bằng trung bình sketch cùng lớp A khác nguồn, p bằng trung bình dương A khác ID, n bằng trung bình photo cùng lớp B với n khác ID. Phân tích nhân tố chính xác có hằng C, hiệu ứng riêng Q,P,N, tương tác I=QP+QN. Không có tương tác PN. Tính từng phần trên cặp đã sai, báo tỷ trọng có dấu của C−m. Đo riêng tỷ lệ đổi dấu nếu thay từng yếu tố, mọi nhãn chỉ đọc sau chấm. Thử thay q bằng một sketch khác cùng nguồn và nguồn khác cùng lớp, lấy đều trong từng tập sketch. Báo tỷ lệ thiếu. Không sửa bảng xếp hạng.

H1. Trên tổn thất Psham sau hạng 1.000, Q riêng giải thích nhiều hơn I. H2. P riêng lớn hơn N riêng. H3. Thay q bằng bản vẽ khác cùng nguồn đủ đảo trên 50% khối lượng sai có đối chứng. H4. Khi đổi nguồn, tỷ lệ đảo cao hơn ít nhất 10 điểm phần trăm. Cần CI95 dưới vượt ngưỡng từng phép. Giữ CLIP, NP, FP, Psham. Trên mỗi dương sai lấy một âm đều nhân n/(Rr), seed 42,43. Bootstrap ghép 25 lớp 10.000 lượt seed 42, giữ tham chiếu cố định. Không dùng các giá trị giả định cho suy luận.

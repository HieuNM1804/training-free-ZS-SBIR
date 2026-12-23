# Tín hiệu lớp tại ô có nét và ô phẳng

[Kế hoạch](ink_vote-plan.md) · [Trích xuất GPU](../../../experiments/ext1_pair_replay/ink_vote.py) · [Phân tích CPU](../../../experiments/ext1_pair_replay/ink_vote_report.py) · [Dữ liệu](ink_vote.npz) · [Thống kê](ink_vote.txt)

Trên Sketchy Ext‑1 phát triển, dùng 25 tâm photo loại riêng ảnh nguồn của query để đo tín hiệu sau trích xuất. Giữ mọi ảnh trùng. Đầu đọc F/F. Tesla T4. Sai lệch tối đa 2,14 × 10⁻⁷ khi tái tạo vector, 6,80 × 10⁻⁸ khi tái tạo biên lớp bằng tổng biên trên hai nhóm ô. Hai sketch có dưới hai ô mang nét vẫn tham gia phân tích chính.

Trung bình theo sketch, 50,04% ô có nét và 5,90% ô phẳng chọn đúng lớp. So hai bản vẽ cùng nguồn bằng [quy tắc cặp](ratio_pairs.md), phía tỷ lệ Euclid cao hơn mất 10,64 điểm phần trăm phiếu đúng ở ô có nét và 0,32 ở ô phẳng, chênh hai nhóm −10,31 [−12,41, −8,24]. Cố định số ô phẳng, chênh còn −10,51 [−13,12, −7,93]. Biên L2 trên ô có nét đã thấp hơn 0,04435 trước khi áp trọng số attention. Sau khi áp còn thấp hơn 0,04290. Đo trên cùng value, không suy ra bước nào trong 11 block trước gây ra sai lệch.

**Không qua kiểm định.** Đồng thuận cosine thấp hơn 0,0180 nhưng khi xếp cặp theo cosine, bên có đồng thuận cao hơn chỉ hơn 1,336 điểm AP sau trừ tâm [−0,210, 3,075]. Khi khớp số ô phẳng là +2,399 [−0,026, 4,956]. Không xây dựng phép chọn patch theo đồng thuận này. Dự đoán qua tâm lớp dùng nhãn chỉ là chẩn đoán.

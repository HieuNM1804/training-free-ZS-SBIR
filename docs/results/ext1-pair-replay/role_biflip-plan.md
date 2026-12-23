# Hai lần đảo ngược nhau trên cùng cặp photo

18/12/2026 · research/within-source-tradeoff · 4922e206 · dự kiến GPU T4. Chỉ Ext‑1 phát triển. Cố định z, so h → z (cùng hướng, đổi hệ số, đối chứng âm), W₀ → z và R → z. Không can thiệp. Trích đặc trưng không nhãn, sau đó dùng toàn bộ 14.179 × 17.100 điểm, mọi bản trùng, evaluator chuẩn. Không đổi phương pháp.

Với cùng cặp photo p, n khác lớp, nếu một sketch của lớp p làm p vượt n, một sketch lớp n làm n vượt p, hai lần sửa ngược nhau không thể cùng xuất phát từ một ưu tiên riêng mỗi ảnh cộng lên một phép biến đổi tăng của điểm cũ. Tương tự cho hai lần làm sai. Chỉ tính mâu thuẫn khi điểm phân biệt nghiêm ở cả hai lần. W₀ và R là hai mốc đã có, tác động của phép đổi từ điển và phép đo cùng thay đổi ở W₀ → z.

Tách hiệu AP chính xác theo từng đảo qua n. Với r₀(j), r₁(j) là hạng positive thứ j, F(k) là tổng j/(m r₀(j)r₁(j)) đến k. Trọng số của mỗi đảo qua n là độ dốc dây cung F giữa hai số positive trước n, đặt 0 nếu bằng nhau. Cộng có dấu cho đúng hiệu AP. Báo tổng tăng, giảm và tổng phần nhỏ hơn của tăng hai chiều cho từng cặp. Không gọi khối lượng đảo này là cận trên cải thiện. Phép đo khác cho lỗi còn lại ở z dùng trọng số 1/[m(m+k)] với k số negative trước p. Tổng min hai chiều ở đây là cận dưới mức mất AP sau bất kỳ hiệu chỉnh ưu tiên cố định, bỏ qua hòa đầu vào và yêu cầu không phá hòa theo truy vấn ở đầu ra.

Bác bỏ giải thích chỉ bằng ưu tiên cố định nếu có khối lượng mâu thuẫn vượt nhiễu ở h. Kiểm tra độ lớn thực tiễn ở 1,5 điểm. Ghi cả tỷ lệ chưa giải thích và cận dưới riêng. Lấy lại 25 lớp theo cụm ghép 5.000 lần seed 42, giữ gallery gốc, tính lại min sau nhân số lần lấy lớp. Không dùng để chỉnh điểm.

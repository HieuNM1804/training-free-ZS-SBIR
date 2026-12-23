# Một tên có thực sự quyết định lần đảo hạng?

22/12/2026 · `research/b1-risk-weighted-witness` · Nền `4922e206` · Ext‑1 phát triển · [Đăng ký](role_b1witness-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_b1witness.py) · [W₀](../../../experiments/ext1_pair_replay/role_b1witness_w.py) · [Kiểm thử](../../../experiments/ext1_pair_replay/check_role_witness.py) · [Phân tích](../../../experiments/ext1_pair_replay/role_b1witness_report.py) · [Bảng](role_b1witness.txt) · [Dữ liệu B1](role_b1witness.npz) · [Dữ liệu W₀](role_b1witness_w.npz).

**Một tên có thể gây đảo hạng khi thêm riêng vào hai tên được chỉ ra bằng nhãn. Điều đó không đảm bảo khi bỏ đóng góp của nó khỏi 601 tên, thứ tự sẽ trở lại đúng.** Khác biệt này lớn hơn ở B1 so với W₀. Không có bằng chứng đủ mạnh để hạ trọng số một tên mỗi ảnh.

Nghiên cứu trên nhóm [chỉ M đủ để đảo dấu K](role_b1risk.md), đóng góp 12,576 điểm mất ở B1 và 6,812 ở W₀. Mẫu được tái tạo đúng số lượng từng nhóm cho từng sketch. Gọi k là tên có tích pᵢrᵢ(b) cao nhất giữa truy vấn và ảnh sai b. k quan sát được từ một cặp bất kỳ, còn việc b có sai hay không đòi hỏi nhãn. Đủ là k nằm ngoài cặp đo và đưa một mình vào tổng hai tên đã lật được dấu. Cần là k ngoài cặp và bỏ đóng góp đó ở cả hai photo với các hệ số giữ nguyên làm đúng lại thứ tự toàn phần.

| Tỷ lệ theo phần mất AP trong nhóm | B1 | W₀ |
|---|---:|---:|
| Đủ |66,02%|78,38%|
| Cần |35,69%|69,82%|
| Cần nếu được phép biết đáp án để chọn tên bất kỳ ngoài cặp |48,13%|72,11%|
| Cả đủ và cần |28,77% [25,42, 32,44]|56,78% [49,36, 63,35]|
| Cả hai và k không đứng đầu trên cặp với ảnh đúng |23,94% [21,61, 26,49]|50,53% [45,08, 55,44]|

Trên W₀, trường hợp k vừa đủ vừa cần kèm điều kiện khác tên đầu ở ảnh đúng chiếm 3,442 [2,733, 4,279] điểm mất. Ngưỡng 50% cho tỷ lệ trong nhóm không được xác nhận qua CI. Khi chỉ xét k vừa đủ vừa cần, cùng tên này đứng đầu tích trên 38,49% ảnh thuộc lớp gây nhầm và 12,08% ảnh đúng. Ở B1 là 51,40% và 23,12%. Có thể là cả dấu hiệu chung của lớp đối thủ và tín hiệu giúp tìm một số ảnh phù hợp. Việc đo có điều kiện trên lỗi không cho phép suy ra tác dụng thuần khi can thiệp trên mọi cặp.

Dừng quy tắc xóa tên theo cặp. [Thử nghiệm biểu diễn theo thông tin hoán đổi](role_b1swap-plan.md) đặt câu hỏi liệu một ảnh có thể mã hóa mức độ tin cậy của từng phép so sánh ngay từ trước truy hồi. CLIP B/32 khóa, đủ ảnh và bản trùng. CI95 ghép 25 lớp truy vấn, 5.000 lần seed 42, giữ gallery và các phần đối chiếu cố định. Lần đầu SHA‑256 `11ede56dfdf672c3c570c07bed16bbd999761751945508d60445424acadcfe95` dừng khi lưu do thiếu import metric. Đã bổ sung import và chạy lại cả hai lượt với cùng seed.

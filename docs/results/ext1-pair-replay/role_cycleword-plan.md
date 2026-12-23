# Tên còn nhận ra chính nó sau khi đổi ngữ cảnh hay không?

22/12/2026 · `research/role-cycle-reliability` từ `4922e206` · Ext‑1 phát triển, toàn bộ 14.179 sketch và 17.100 photo, giữ trùng. T4 0 B1 và W₀ trên 601 tên. T4 1 Z trên 32.875 từ đơn CLIP. Mỗi lượt dùng một từ điển, hai mẫu câu có sẵn và CLS gốc đã kiểm tra. Không nhãn, gallery, ảnh khác hay tham số được học trong bộ mã hóa. Không thay điểm, không rerank, không tăng cường dữ liệu.

[Đổi từ điển và cách đọc](role_duo.md) cho thấy trên 601 tên riêng cách đọc đã đem lại 5,785 điểm. [Độ dài thay đổi câu](role_prior.md) chưa giúp chọn tên. Câu hỏi tiếp theo là sự có mặt của những tên cạnh tranh có biến đổi kết luận không. Giả thuyết H là những tên khó nhận diện qua lại giữa câu vẽ và câu chụp dễ đem lại đồng thuận sai giữa hai ảnh. Dùng phép dual softmax trong [Sun và cộng sự, LoFTR, CVPR 2021, mục 3.3](https://openaccess.thecvf.com/content/CVPR2021/papers/Sun_LoFTR_Detector-Free_Local_Feature_Matching_With_Transformers_CVPR_2021_paper.pdf) để đo độ tin cậy của cặp văn bản đã biết. Không dùng mô hình hay trọng số LoFTR. Phép ghép hai chiều có sẵn, phần cần kiểm chứng là khả năng chuyển độ tin cậy từ văn bản sang truy hồi.

Với S = 100 D Fᵀ theo CLIP, đặt rᵢ = softmax hàng(S)ᵢᵢ softmax cột(S)ᵢᵢ. Điều kiện hóa xác suất từ của mỗi ảnh trên sự kiện đúng tên ở hai chiều, p′ᵢ = pᵢ rᵢ / ⟨p,r⟩. B1 chỉ có một phân bố ở sketch và giữ giải mã, beta 30, toàn bộ tên. W₀ và Z thay cùng luật trên cả hai ảnh, giữ 100 và tích vô hướng. Đối chứng hoán vị r tức cùng phổ và khác tên, seed 42. Nếu r bão hòa, báo trực tiếp tỷ lệ r > 0,99, tổng biến phân p sang p′ và trần chọn sau chấm. Không đổi nhiệt độ.

Giữ nếu tăng ≥1,50 mAP@all và cận dưới CI95 ghép 25 lớp 5.000 lượt seed 42 dương so gốc và hoán vị. Báo B1, W₀ và Z riêng. Không nhận công của thay baseline. Chỉ dùng nhãn khi chấm. Tái lập đủ ba mốc và đo lại P@100, AP@200, P@200. Đo cả mức giảm trên từng sketch để tránh chỉ báo trung bình.


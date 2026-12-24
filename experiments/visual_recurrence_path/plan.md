# P122 · Tách ảnh hưởng của query, self, CLS và MLP lên sự lặp lại của ảnh sai

Khóa 2026-12-25T04:26:20.9009908+07:00. Giữ nguyên 16 cấu hình P109 và đo chéo lớp P121 trên Ext‑1. Đã biết mAP của P109. Chỉ chẩn đoán, không chọn bằng mAP. RGB độc lập, một sketch, giữ bản trùng, evaluator tách rời. Không dùng phân bố hay nhãn trong truy hồi.

P121 cho CLIP 12,984 và FP 1,449 sau chuẩn hóa. Chỉ số chính là 17.100 lần giao giữa hai phân bố đã chuẩn hóa của tổn thất và lượt sai top 200, trừ nền tráo ID trong từng lớp photo, trung bình đều cặp lớp truy vấn khác nhau. Báo song song số gốc nhân 100. CI95 ghép theo 25 lớp, 10.000 mẫu, seed 42.

Dự đoán thành phần chính là CLS tự đọc chính nó ở block 12. Đo CLIP trừ AR (bỏ self, giữ các phép tính còn lại) và AR trừ FP. Yêu cầu cả mức giảm khi bỏ self và chênh giữa hai mức giảm có cận dưới dương. Đối chứng kiểm tra CLS cộng vào vector XN trừ BN, XF trừ BF. Dự đoán bỏ self có ảnh hưởng lớn hơn bỏ đường cộng với cả hai query. Đo NP−Qfix, NP−Pfix, NP−FP để tách hai miền khi giữ nguyên đường đọc. Đối chiếu thêm bước cuối theo thứ tự NP → BN → XN → FN → AR và FP → BF → XF → FF → FAR. Nếu bất kỳ yêu cầu nào trượt, loại giải thích chính và lưu đầy đủ, không đảo dự đoán. Không áp đặt là phân rã nhân quả bất biến theo thứ tự.

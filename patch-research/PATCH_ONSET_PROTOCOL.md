# Vị trí hữu ích xuất hiện khi nào?

[Phân rã theo tầng và vị trí, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/5085a2b8c298edeadc46b9ffe6df5f64-Abstract-Conference.html). [P1095](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/research/image-text/image-text/P1095) đo toàn ảnh. Ở đây giữ nguyên photo FP, đọc 49 patch sketch qua cùng V và đầu chiếu FP sau 0–11 block, thêm sau attention 11 trước MLP.

**Hậu kiểm có nhãn.** Chọn vị trí bằng AUC trên A, đo AP tại tầng đó và tại 11 trên B, đảo chiều [như trước](PATCH_OBJECTIVE_PROTOCOL.md). So xáo vị trí giữa sketch, kỳ vọng chọn đều và chọn tại 11. Nếu trước MLP đã chuyển được vị trí tốt gần như sau MLP (hụt dưới một điểm cả hai split), đào sâu attention. Nếu chưa, tách riêng tác động MLP. Chỉ đo thông tin đọc được. [Kiểm tra](GOAL.md).

# Có ô nào dễ khớp nhầm với nhiều khái niệm?

[Hubness](https://jmlr.org/papers/v11/radovanovic10a.html) và [QB-Norm, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Bogolin_Cross_Modal_Retrieval_With_Querybank_Normalisation_CVPR_2022_paper.pdf). Khác [hiệu chỉnh tên](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/017131c0/docs/PUBLIC_WORD_CALIBRATION_VI.md), coi 49 patch FP của một sketch là 49 ứng viên. Đếm số vector trong từ điển CLIP cố định chọn mỗi ô bằng cosine. Không giả định từ nào vô can.

**Hậu kiểm.** Với hai photo đúng và sai liền hạng theo cực đại patch trong top 200, dự đoán photo đúng chọn ô ít phiếu hơn. Cân hai chiều như [trước](BILATERAL_RESULTS.md). So trí số khi xoay trực giao cả từ điển và khi tráo ô, seed 42. Báo thêm theo FP, P376 và hạng 201–1000. Chỉ phát triển nếu CI95 ghép lớp vượt 50% và hơn hai đối chứng ở cả hai split. [Cấu hình](GOAL.md).

# Phản ứng của từ với ngữ cảnh giúp chọn tên nhưng chưa đủ ổn định để chốt phương pháp

18/12/2026 · Sketchy Ext‑1 phát triển · research/depiction-role-prior trên e04f01ef · Kaggle Tesla T4. [Kế hoạch D](role_prior-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_prior.py) · [CPU](../../../experiments/ext1_pair_replay/role_prior_report.py) · [Dữ liệu](role_prior.npz) · [Kết quả](role_prior.txt)

## Kết quả và quyết định

D ước lượng mức tương đối của từng từ trong danh sách vật thể dựa trên hiệu vector của hai câu, bỏ chính chuỗi đang đo. Cụ thể, lấy chênh hai log mật độ kernel của đáp ứng từ, một phía là 601 tên Open Images và phía kia là 32.875 từ đơn từ tokenizer. Mỗi ảnh chỉ dùng một phân bố CLIP trên các từ đơn với prior này. Không sử dụng đặc trưng từ toàn gallery khi mã hóa. Không có điểm phụ. Mỗi bảng phân bố dài 32.875 số, riêng gallery float32 khoảng 2,09 GiB.

| Phép so trên Ext‑1 | mAP | D trừ mốc, CI95 | Số lớp D tăng |
|---|---:|---:|---:|
| B1 |68,803|+7,717 [3,255, 12,864]|20/25|
| W0 |74,587|+1,932 [−3,061, 8,000]|8/25|
| B1 × W0 |74,668|+1,852 [−2,541, 7,167]|8/25|
| [N, đồng đều trên từ đơn](native_support.md) |75,101|+1,418 [0,518, 2,346]|20/25|
| D |76,519| | |

P@100 đạt 81,280, tăng 4,314 [0,255, 9,214] so B1 × W0. Mức tăng mAP so với B1 × W0 không ổn định, **loại D**. Bootstrap 25 lớp seed 42 với 5.000 lần lấy mẫu, giữ nguyên gallery. Khoảng cho từng so sánh chưa hiệu chỉnh sau quá trình khám phá.

## Tách biên độ và thứ tự

[Thiết kế](role_controls-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_controls.py) · [CPU](../../../experiments/ext1_pair_replay/role_controls_report.py) · [Dữ liệu](role_controls.npz) · [Bảng](role_controls.txt)

Thay hiệu bằng tổng cho mAP 5,498 khi chưa khớp độ lớn, log prior trải từ −46,59 tới 27,19 so với −1,56 tới 1,14 ở D. So sánh công bằng hơn bằng cách phân bổ cùng dãy log prior theo thứ tự từng biến kiểm soát. Các khóa bằng nhau dùng trung bình tại nhóm, gây sai lệch tuyệt đối trung bình dưới 0,000002. Tính lại D bằng khoảng cách trực tiếp, khớp log prior gốc và mọi AP. Cận mAP của D khi thay thứ tự trong mọi nhóm hòa là [76,515, 76,524].

| Thứ tự dùng gán prior | mAP | D trừ đối chứng, CI95 |
|---|---:|---:|
| Tổng hai vector text |75,121|+1,399 [−0,425, 3,536]|
| Độ dài hiệu |73,743|+2,776 [1,322, 4,215]|
| Đảo ID BPE |74,792|+1,728 [0,303, 3,345]|
| Ngẫu nhiên seed 42 |74,761|+1,759 [−0,006, 3,670]|

Khoảng phân vị cho hiệu nhỏ nhất trên bốn đối chứng [−0,492, 2,652]. Chưa chứng minh hướng dịch chuyển tốt hơn thông tin nội dung trong retrieval. Đối chứng ngẫu nhiên một seed chưa đo biến thiên giữa các phép hoán vị.

## Phản chứng về mạo từ

[Thiết kế](role_article-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_article.py) · [CPU](../../../experiments/ext1_pair_replay/role_article_report.py) · [Dữ liệu](role_article.npz) · [Bảng](role_article.txt)

Đổi riêng mạo từ a/the để đo đáp ứng của embedding text. Dùng làm tham chiếu 246 tên Open Images có chuỗi token khác toàn bộ tập từ đơn. Đánh giá phân biệt 355 token thuộc Open Images từ 355 đối chứng cùng độ dài, ghép tối ưu theo khoảng cách ID, trung vị cách 4 ID. Trong điều kiện này, AUC của D gốc là 0,935, riêng đổi a/the trong câu drawing đạt 0,959, trong câu photo đạt 0,943. Cả hai vượt ngưỡng 0,9. Đổi drawing/photo và giữ nguyên a đạt 0,934, giữ nguyên the đạt 0,877.

Hiệu ứng dự báo tên đã có khi miền không thay đổi, nên không dùng AUC này để kết luận đã tìm ra trục domain gap. Đích là tư cách thành viên một danh sách, không phải nhãn từ loại hay độ đúng của vật thể trong ảnh. Tham chiếu rời theo chuỗi token vẫn có thể có chung thành tố từ ghép hoặc họ nghĩa. Không dùng ảnh ở phép thử này.

## Đối chiếu literature

[Parts of Speech-Grounded Subspaces, NeurIPS 2023](https://papers.neurips.cc/paper_files/paper/2023/hash/07cf32cf61224da628157b7ed0ce994a-Abstract-Conference.html) đã nghiên cứu liên hệ giữa từ loại và cấu trúc không gian CLIP, với mục tiêu học không gian con. [CaSED, NeurIPS 2023](https://papers.neurips.cc/paper_files/paper/2023/file/619cbddb92b8c6fecaf2b86463153be9-Paper-Conference.pdf) khai thác tên từ kho chú thích bên ngoài. [SpLiCE, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/996bef37d8a638f37bdfcac2789e835d-Abstract.html) phân rã biểu diễn CLIP theo các khái niệm. Điểm cần xác minh thêm là khả năng dùng biến thiên của cùng một từ khi đổi mạo từ để tự xây dựng tập tên truy hồi xuyên miền, cùng tác động tới lỗi xếp hạng. Các đối chứng hiện tại chưa chứng minh được tính mới hoặc mức cải thiện cần thiết.

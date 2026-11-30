# Mốc nghiên cứu: hiệu năng và novelty vẫn là hai yêu cầu chưa đồng thời đạt

Mục tiêu cập nhật cho phép hai method có novelty và ablation riêng, hướng đến khoảng 80/77/80 trên Sketchy Ext-1/Ext-2/TU-Berlin. Không gradient, training; mọi phép tính và inference chạy Kaggle offline. Goal vẫn active.

Đã chấm và kiểm chứng full ba benchmark: semantic 75,342/72,687/73,459; donor64 80,137/75,729/78,132; DualPrompt+donor64 80,834/76,513/78,397; WaffleCLIP+donor64 80,341/75,873/79,284. Đây là prior-art controls, chưa đủ novelty. Không ghép cấu hình thắng riêng từng dataset thành một method. [Bằng chứng](TWO_MECHANISM_RESULTS_VI.md)

Các pilot mới: PerceptionCLIP +0,127/+0,885 trên Sketchy nhưng gần uniform context; DCLIP −0,431/+0,232 với 179/601 từ có mô tả. Không phát triển hai control này thành contribution.

Chẩn đoán có tên lớp cho thấy thiếu cách gọi concept là nút thắt đáng kể: thêm tên còn thiếu cho +6,643/+2,171/+5,489. Tuy nhiên đây là thông tin đích; public20.558 từ chỉ +1,818/−0,531/+0,742. Tách tử số và mẫu số không tìm được cơ chế hiệu chỉnh hợp lý. Không được gọi kết quả có tên lớp là method không nhãn. [Độ phủ](VOCABULARY_BOTTLENECK_RESULTS_VI.md), [từ điển công khai](PUBLIC_VOCABULARY_RESULTS_VI.md), [can thiệp đại số](LEXICAL_COMPETITION_RESULTS_VI.md)

Nhóm oracle cho phép ghép đúng 25/25,21/21,28/30 nhóm bằng Hungarian. FINCH không nhãn level0 tăng +3,844/+2,678/+4,064 trên pilot, nhưng level2 tụt TU xuống52,617. Điểm witness từ miền đối diện chưa hơn noun control với độ bất định đủ thuyết phục; dừng hướng gate này. [Nhóm oracle](DOMAIN_GROUP_RESULTS_VI.md), [FINCH](FINCH_GROUP_RESULTS_VI.md), [merge diagnostic](CROSS_DOMAIN_MERGE_RESULTS_VI.md)

Không tuyên bố generic hierarchy matching là mới: [Hierarchical OT, NeurIPS2019](https://proceedings.neurips.cc/paper_files/paper/2019/file/e41990b122b864f164d2ab96e8322690-Paper.pdf), [Hierarchy matching, AISTATS2020](https://proceedings.mlr.press/v108/alvarez-melis20a.html), [Bayesian hierarchical cross-clustering, AISTATS2011](https://proceedings.mlr.press/v15/li11c.html) đã bao phủ nhiều nguyên lý liên quan. Bayesian multiview clustering cũng có prior gần đây; chưa có đối chiếu đủ để chọn một biến thể làm contribution.

Runtime hiện có cache đầy đủ Sketchy và TU-Berlin tại /kaggle/working/clip-rank; hai T4. Phiên từng reset, cache đã phục hồi và baseline tái lập. Mọi kết quả trên đã xuất archive, kiểm tra SHA-256 và commit cục bộ; không push. Mốc gần nhất cross-domain-merge a954690; FINCH1ea2e53; fullpaired3f285e9. Cần kiểm tra runtime/PID thật trước mọi lần tiếp tục; không suy trạng thái từ log cũ.

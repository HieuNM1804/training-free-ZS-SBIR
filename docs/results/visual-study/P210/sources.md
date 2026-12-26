# P210 · Đối chứng mẫu câu và dịch cuối

Sain và cộng sự (CVPR 2023, phụ lục A, https://openaccess.thecvf.com/content/CVPR2023/supplemental/Sain_CLIP_for_All_CVPR_2023_supplemental.pdf) huấn luyện prompt thị giác và LayerNorm của transformer. P210 thay đổi duy nhất mẫu đã có và trạng thái β cuối sau 49 patch trong từng ô. Không học gì từ ảnh.

Zhang và cộng sự (https://arxiv.org/abs/2512.08606) nghiên cứu ảnh hưởng của mẫu câu trong phân loại vài mẫu bằng prompt rỗng và hiệu chỉnh có huấn luyện. Ở đây, cộng cùng một hằng số cho toàn bộ logit của một ảnh triệt tiêu trong softmax. Nếu mẫu P và D khác nhau chỉ bởi một dịch chung của mọi vector từ đã chuẩn hóa thì thứ hạng không đổi. Khác biệt giữa các ô cho biết phần phụ thuộc từ hoặc tương tác với phép chiếu đáng xét. P, D thay cả danh từ và mạo từ nên không quy về riêng một từ. Không tuyên bố đóng góp mới từ phép hoán đổi mẫu.

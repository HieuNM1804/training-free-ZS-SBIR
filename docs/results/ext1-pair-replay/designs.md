# Ba phép thay thế độc lập, chỉ Sketchy Ext‑1

Dưới đây là thiết kế trước khi thử. [MVP hướng 2](paired-domain.md) đã bị loại. Hướng 1 và 3 chưa chạy. Mỗi MVP dùng CLIP ViT‑B/32 đóng băng, một lượt mỗi ảnh, không text, gradient, ảnh seen, TTA, thống kê gallery hay thay đổi danh sách. F là đầu đọc fixed-prefix 49 patch của zero-data. Giữ normalization và evaluator. Từng hướng chạy riêng, không cộng điểm hay chọn theo query.

**Quy tắc chung.** Chấm đủ mAP@all và P@100. Chỉ giữ nếu mAP ≥ 71,39 và cận dưới 95% của ΔmAP ghép cặp trên 5.000 bootstrap cụm lớp dương với cả 69,159 và 69,389. Đồng thời cần đúng dự đoán cơ chế bên dưới. Đo sửa cũ và mất mới theo [phân rã](README.md). Mức 73,50 là trung bình khác giao thức, không lấy một điểm Ext‑1 trừ trung bình này. Không quét layer, tham số hay thêm nhánh cứu kết quả.

Bốn đối chiếu xuyên suốt là [CLIP-SBIR](https://openaccess.thecvf.com/content/CVPR2023/html/Sain_CLIP_for_All_Things_Zero-Shot_Sketch-Based_Image_Retrieval_Fine-Grained_or_CVPR_2023_paper.html) học prompt cho sketch và điều chỉnh [LayerNorm](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Sain_CLIP_for_All_CVPR_2023_supplemental.pdf), [ClearCLIP](https://arxiv.org/abs/2407.12442) thay cách đọc attention và residual cho dự đoán dày, [TraceCLIP](https://arxiv.org/abs/2607.26107) tách đóng góp patch vào CLS và hiệu chỉnh liên kết bằng ngữ nghĩa, [Is CLIP Cross-Eyed?](https://arxiv.org/abs/2604.05971) điều chỉnh thiên lệch trung tâm. Chưa có bằng chứng ở đây rằng các kỹ thuật đó thất bại trên cùng giao thức. Đây là so sánh giả thuyết với cơ chế đã công bố.

### Điều cần chứng minh vượt ra ngoài tiền lệ

| Hướng | So sánh trực tiếp với công trình gần nhất | Phép kiểm tra có thể bác bỏ lời giải thích |
|---|---|---|
| 1 | ClearCLIP bỏ residual và FFN ở tầng cuối để đọc vùng. Cross-Eyed kiểm tra thiên lệch vị trí khi pooling. Ở đây giữ tâm mới ở block 11 và ràng buộc khoảng cách patch trong từng photo. | So với chỉ dịch tâm, phải giữ được khả năng hạ hạng ảnh sai. Lùi một block đơn thuần đã làm mất 0,954 mAP. |
| 2 | TraceCLIP hiệu chỉnh liên kết patch bằng ngữ nghĩa từ đóng góp vào CLS. Cross-Eyed phân phối lại attention theo vị trí. Câu hỏi ở đây là vị trí ô phẳng chứa thông tin nào dẫn đến nét cụ thể. | Nếu xuất phát đều trên ô phẳng qua cùng ma trận cho kết quả tương đương, không thể quy lợi ích cho vị trí đọc. |
| 3 | CLIP-SBIR học tương ứng qua xáo patch cho bài toán fine-grained. TraceCLIP cũng khai thác đóng góp patch. Giả thuyết riêng là cặp sai có ít hướng chung độc lập ở cùng mức cosine. | Giữ cosine gần bằng và giữ lớp đối thủ. Dữ liệu hiện tại chưa ủng hộ dự đoán gộp này. |

Đây là phép đối chiếu về thiết kế. Chưa tái lập bốn bài trên cùng evaluator. Không có cơ sở quy mọi lỗi cho texture, nền hoặc vị trí. Đánh giá chính là AP theo lớp. Bản vẽ lại của cùng một photo chỉ dùng cho chẩn đoán, chưa đo nhận dạng đúng instance.

## 1. Giữ khoảng cách giữa các patch photo qua block 11

Ở B, lùi photo sửa nhiều lỗi hơn lùi sketch. Nhưng lùi photo gây 12,253 điểm mất mới. Giả thuyết cần kiểm tra là biến dạng tương đối giữa patch làm hỏng thứ tự trong khi hướng chung sau block có ích. Với X,Y là các hàng token photo trước và sau block, đặt H là phép trừ trung bình theo patch.

$$
\begin{aligned}
H&=I-\mathbf1\mathbf1^T/49,\quad A=HX,\quad B=HY\\
R_*&=\arg\min_{R^TR=I}\|AR-B\|_F^2\\
Y_*&=\mathbf1\bar Y+AR_*\\
f_p&=F(Y_*),\quad f_q=F(Y_q).
\end{aligned}
$$

Giữ tâm mới và mọi khoảng cách cũ ngay trước đầu đọc. Không đảm bảo điều đó sau LayerNorm. [Procrustes](https://doi.org/10.1007/BF02289451) là phép đã biết. Câu hỏi riêng là liệu cưỡng chế đẳng cự trong một bước chuyển cụ thể phía photo có bảo toàn phân biệt lớp. Bốn bài trên không áp ràng buộc này. SVD thu gọn trong không gian hàng, O(49²d + 49³) mỗi photo, d=768. Không tham số, một cosine. Đối chứng chỉ tịnh tiến dùng R=I và lùi nguyên block. Bỏ nếu không hơn tịnh tiến, không giảm lỗi mới so với lùi photo hoặc chi phí B không giảm. Đo B cả trên cặp gốc và bằng phân nhóm lại để phát hiện lỗi mới.

## 2. Chuyển attention của ô phẳng đến lần chạm nét đầu tiên

A chiếm 62,51% số điểm mất zero-data. [Thống kê cũ](../ext1-visual-error-audit/README.md) cho thấy 29,85% attention sketch rơi vào ô không có biến thiên nội bộ. Chúng vẫn có thể chứa ngữ cảnh. Kiểm tra giả thuyết địa chỉ đọc hữu ích nhưng value cục bộ không đáng tin. S gồm các ô có tổng sai phân nội bộ khác 0, U là phần bù. P là attention patch sang patch nguyên bản của block 11, bỏ CLS, chuẩn hóa từng hàng rồi lấy trung bình head. Với mỗi hàng a của fixed-prefix, dùng xác suất điểm đến đầu tiên.

$$
\begin{aligned}
T&=(I-P_{UU})^{-1}P_{US}\\
a'_{S}&=a_S+a_U T,\qquad a'_U=0\\
f_q&=F(Y_q\,;a'),\qquad f_p=F(Y_p).
\end{aligned}
$$

P dương bảo đảm chạm S nếu S khác rỗng. Giữ nguyên đầu đọc khi S hoặc U rỗng. Không tham số, thêm O(49³ + 12·49²) cho sketch, mỗi ảnh một vector. [Jiang và cộng sự](https://openaccess.thecvf.com/content_iccv_2013/papers/Jiang_Saliency_Detection_via_2013_ICCV_paper.pdf) dùng thời gian hấp thụ ở biên cho saliency. Ở đây đo đích chạm nét, không dùng prior tâm, ảnh biến đổi, text hay bản đồ lớp. Đối chứng xóa rồi chuẩn hóa phần còn lại và chuyển đều cùng lượng attention lên S. Sau [chẩn đoán đường đi](escape.md), thêm đối chứng phân đều khối lượng trên U rồi đi qua cùng T, cô lập riêng vị trí xuất phát. Bỏ nếu không hơn từng đối chứng hoặc không giảm chi phí A. Nếu chỉ giữ patch có nét là đủ, giả thuyết về đường đi sai.

## 3. Biểu diễn hai hướng độc lập của bằng chứng patch

C dai dẳng khi lùi từng phía, nhưng một mình C quá nhỏ. Nhắm thêm phần B không được sửa trong cả hai phép lùi đơn. Giả thuyết một hướng thị giác lặp lại nhiều nơi đủ đánh lừa tổng vector. Dùng các đóng góp patch Z của fixed-prefix trước chuẩn hóa cuối, mỗi hàng là tổng value theo head đã nhân attention, qua các phép chiếu tuyến tính của đầu đọc. Không đòi hỏi cùng vị trí hay đồng dạng đường viền.

$$
\begin{aligned}
M_x&=Z_x^TZ_x,\qquad \Phi(x)=C_2(M_x)\\
G_{xy}&=Z_xZ_y^T,\qquad D=G_{xy}G_{xy}^T\\
K(x,y)&=\langle\Phi(x),\Phi(y)\rangle_F=((\operatorname{tr}D)^2-\operatorname{tr}(D^2))/2\\
s(x,y)&=K(x,y)/\sqrt{K(x,x)K(y,y)}.
\end{aligned}
$$

$C_2$ là ma trận mọi định thức con cấp hai. Dùng [đồng nhất thức Binet–Cauchy](https://alex.smola.org/papers/2006/VisSmoVid06.pdf), nên K bằng tổng bình phương các định thức con cấp hai của G. Nếu G chỉ có một hướng chung thì K bằng 0 bất kể biên độ. Nếu một ảnh suy biến hoàn toàn cho điểm 0 và báo số ca. Đây là cosine của một biểu diễn riêng từng ảnh, đánh giá trên mọi cặp, không rerank. Dùng bậc 2 cố định, không điều chỉnh. Lưu 49×512 số mỗi ảnh, O(49²·512 + 49³) mỗi cặp. Chi phí lớn và mất dấu hướng là rủi ro thực tế. Bốn bài trên không kiểm tra điều kiện hai hướng chung. Đối chứng trực tiếp là cosine của M trên cùng Z và moment căn có dấu trong hồ sơ. Bỏ nếu không hơn các đối chứng hoặc không giảm tổng chi phí B+C. Một hướng mạnh có thể vẫn lấn át khi đi cùng nhiễu. Nhiều hướng có thể chỉ là nền. Không suy từ hạng hai ra hai bộ phận vật thể.

**Thứ tự ban đầu** là 1, 2, 3. Sau [đối chứng](controls.md), hạ ưu tiên cả ba. Hướng 2 đã trượt ngưỡng. Mỗi nguyên lý đều có tiền lệ toán học. Chỉ nên tuyên bố đóng góp sau khi xác minh dự đoán cơ chế, loại giải thích đơn giản hơn và đánh giá chuyển giao ở giai đoạn được phép.


## Tiền lệ gần nhất và giới hạn tuyên bố

[Ouali và cộng sự, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Ouali_Black_Box_Few-Shot_Adaptation_for_Vision-Language_Models_ICCV_2023_paper.pdf) dùng Procrustes với dữ liệu few-shot. Hướng 1 chỉ xét hai trạng thái của một photo. Hướng 2 dùng xác suất điểm đến, khác biến thời gian hấp thụ của Jiang. [Shashua và Hazan, NIPS 2004, mục 3–4](https://proceedings.neurips.cc/paper_files/paper/2004/file/df0e09d6f25a15a815563df9827f48fa-Paper.pdf) đã dùng định thức bậc hai cho vùng ảnh với trọng số theo cửa sổ. Hướng 3 lấy tổng bình phương định thức trên mọi cặp, nhưng riêng việc dùng định thức cục bộ đã có tiền lệ. Đánh giá độ tập trung phổ chỉ kiểm tra động cơ. Với E là tổng bình phương các giá trị kỳ dị, kernel chưa chuẩn hóa bằng E²(1−C)/2. C không quyết định toàn bộ thứ hạng.




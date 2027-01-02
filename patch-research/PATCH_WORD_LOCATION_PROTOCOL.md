# Hai từ cùng được ủng hộ tại một patch?

Từ [thí nghiệm tráo](PATCH_WORD_GROUPS_RESULTS.md), dùng [tích ngoài tại từng vị trí](https://openaccess.thecvf.com/content_iccv_2015/papers/Lin_Bilinear_CNN_Models_ICCV_2015_paper.pdf) trên phân bố từ CLIP. Với từ w, a₍w₎ là tích xác suất P376 của cặp ảnh, r₍w₎ là xác suất từ đó trên từng ô sketch chuẩn hóa tổng 49 ô bằng một. Điểm là tổng a₍w₎aᵤ⟨r₍w₎,rᵤ⟩ cho hai từ khác nhau. Không cắt từ, không chọn bằng nhãn.

Đo riêng bỏ vị trí, tráo vị trí từng từ, cho lặp từ, FP, P376. So cả hai trần biết nhãn chọn giữa điểm mới và P376 hoặc bản bỏ vị trí. [Mục tiêu](GOAL.md) +5 so P376. Dừng nếu kém đối chứng hoặc trần so P376 thiếu 5 ở một split.

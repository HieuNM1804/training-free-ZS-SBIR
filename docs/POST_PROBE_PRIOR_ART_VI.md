# Prior art sau khi đóng concept probing

[LHT-CLIP](https://arxiv.org/html/2510.23894v1) phân tích discriminability ở cấp patch, head và tầng; ba thành phần của pipeline là abnormal token replacement, spatial-semantic reweighting và selective head enhancement. Phân tích chính dùng ViT-B/16 và ViT-L/14. Đây là prior art gần với các can thiệp head/register đã rà, không phải bằng chứng hiệu quả trên ViT-B/32 hoặc ZS-SBIR. Không chọn nguyên tổ hợp này làm contribution mới vì yêu cầu hiện tại là một cơ chế thống nhất, không ghép reweighting/head tricks. Repo chính thức lúc đọc ghi code coming soon: https://github.com/jinxinzhou/LTH-CLIP .

Phiên bản arXiv v2 trả 404; bản v1 đọc được. Trang PDF OpenReview yêu cầu xác minh trình duyệt. Không giả vờ đã đọc bản TMLR cuối hoặc chạy mã chính thức.

[STiTch](https://arxiv.org/abs/2605.21261) dùng caption từ LLM và chuyển dịch/alignment biểu diễn cho composed image retrieval. Không đưa pipeline này vào phiên offline hiện tại vì phụ thuộc không có trong protocol. [TARP](https://www.sciencedirect.com/science/article/pii/S1077314226003401) dùng cache few-shot và Fisher discriminant projection; không phải zero-label SBIR trong phạm vi hiện tại. Các mục này chỉ là rà phạm vi, không phải baseline đã tái lập.

Ứng viên tiếp theo chưa được khóa. Hai pilot concept probing đã bị loại; preimage đúng về đại số không làm cho semantic intervention hiệu quả. Giữ nguyên mục tiêu method độc lập và +4–5 điểm mAP, không thay bằng việc hoàn thành khảo sát hoặc tập hợp đối chứng.

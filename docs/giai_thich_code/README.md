# CS231 · Từ ảnh gốc đến kết quả phân loại độ chín

Đồ án đặt cùng một câu hỏi cho hai cách biểu diễn ảnh: **người thiết kế nên chọn trước tín hiệu màu và hình dạng, hay để một mạng đã học trên ImageNet tự điều chỉnh đặc trưng cho ảnh chuối?** Ba SVM tách riêng tác dụng của màu, gradient và tổ hợp hai loại. ResNet18 đại diện cho nhánh học đặc trưng. Cả bốn dùng cùng danh sách ảnh, nhãn, nhóm và quy tắc chấm điểm. Hai giao thức huấn luyện cho biết kết quả thay đổi ra sao khi giữ riêng một nguồn ảnh để kiểm định.

## Đọc tài liệu theo việc cần hiểu

| Phần | Câu hỏi | Tài liệu |
|---|---|---|
| 1 | Ảnh được tìm, tải và khảo sát ra sao? EDA so sáu hàm hash bằng thí nghiệm nào? | [EDA, đọc theo cell và dòng](01_eda.md) |
| 2 | Ảnh nào bị loại, ảnh nào chỉ gom nhóm? Ai được vào train, val, test? Mask được tạo khi nào? | [Tiền xử lý và manifest](02_preprocessing.md) |
| 3 | Một pixel thành một ô HSV thế nào? SVM học gì, C được chọn ra sao, bootstrap đo gì? | [SVM màu và các hàm dùng chung](03_svm_hsv.md) |
| 4 | HOG giữ thông tin nào khi bỏ màu? Vì sao một ảnh cho đúng 1.764 chiều? | [SVM HOG](04_svm_hog.md) |
| 5 | Ghép HOG và HSV theo thứ tự nào? Tại sao phải nhân trọng số sau khi chuẩn hóa? | [SVM HOG + HSV](05_svm_hog_hsv.md) |
| 6 | Một batch đi qua ResNet18 thế nào? Mô hình học ở lúc nào, chọn epoch và đọc Grad-CAM ra sao? | [ResNet18](06_resnet18.md) |
| 7 | Từ hàng nào của results.csv mà nhóm lấy được số để đưa vào báo cáo? | [So sánh và lựa chọn cấu hình](07_so_sanh.md) |

Mở notebook gốc cạnh chương tương ứng. **Cell được đếm từ 1, kể cả cell Markdown**. Dòng được đếm lại từ 1 trong từng cell. Số này độc lập với bộ đếm chạy `In [ ]` của Jupyter. Có thể tra một phép biến đổi qua tên hàm, hoặc đọc theo thứ tự của notebook để theo một lượt chạy. Các hàm thực sự trùng giữa các SVM được liên kết tới cùng phần chú giải.

## Ảnh đến từ đâu?

| Nguồn ảnh | Công bố của tác giả | Nhóm lấy phần nào để chạy? |
|---|---|---|
| **BananaID**, Mutrofin và cộng sự | 1.960 ảnh gốc cho bài toán độ chín, 4 nhãn, JPEG 384 × 256. Thu thập tại Đông Java, Indonesia, chụp DSLR. [Mendeley V1](https://data.mendeley.com/datasets/h6n5srjjyw/1) | Input Kaggle `anhnguyen7508/bananaid`, nhánh ảnh gốc phân loại độ chín. Giữ tên nhãn dưới dạng chuẩn hóa. Có thể đọc ID quả và góc chụp từ tên file để gom các góc của cùng quả. |
| **BananaImageBD**, Ferdaus và cộng sự | 820 ảnh độ chín gốc ở Bangladesh, kích thước phổ biến 256 × 256, chụp bằng điện thoại. Tác giả còn cung cấp dữ liệu theo giống và bản tăng cường. [Mendeley V2](https://data.mendeley.com/datasets/ptfscwtnyz/2) | Input Kaggle `anhnguyen7508/bananaimagebd`. Lấy phần ripeness gốc. Ánh xạ Green → Unripe, Semi-ripe → Half_Ripe. Nguồn này được giữ riêng trong giao thức external để thử trên điều kiện thu nhận khác. |
| **BananaRipeness_GitHub**, Chuquimarca Jimenez, Vintimilla và Velastin | Tác giả công bố 3.495 ảnh Cavendish thật và 161.280 ảnh tổng hợp. Mendeley chứa metadata và trỏ tới GitHub để lấy ảnh. [Mendeley V1](https://data.mendeley.com/datasets/66kjghpjgy/1) · [Kho ảnh tác giả](https://github.com/luischuquim/BananaRipeness) | EDA tải thư mục `Banana Images/Real Dataset` từ GitHub. Preprocessing dùng bản gắn trên Kaggle `kimlunl/bananaripeness-github`. Nhóm quy ước Class A/B/C/D → Unripe/Half_Ripe/Ripe/Overripe. Đây là phép tương ứng **xấp xỉ** giữa ba cách định nhãn. |

Hai notebook dùng đầu vào thực tế hơi khác nhau. Log EDA ghi tải đủ 3.495 ảnh GitHub và khảo sát 6.275 ảnh tổng cộng. Log tiền xử lý ghi tìm thấy 3.494 ảnh GitHub, tức 6.274 ảnh tổng cộng, rồi giải mã thành công cả 6.274. Chưa có đối chiếu danh sách đường dẫn hai lượt để kết luận file nào tạo chênh lệch một ảnh. Khi giải thích dữ liệu dùng train, lấy **6.274** làm mốc trước lọc. [EDA, cell 5, 7, 23](../../notebooks/eda.ipynb) · [Preprocessing, cell 22–26](../../notebooks/preprocessing.ipynb)

| Nguồn | Ảnh được preprocessing thu thập | Bị loại | Giữ lại | Xanh | Ương | Chín | Quá chín |
|---|---:|---:|---:|---:|---:|---:|---:|
| BananaID | 1.960 | 1 | 1.959 | 408 | 487 | 616 | 448 |
| BananaImageBD | 820 | 7 | 813 | 210 | 203 | 198 | 202 |
| BananaRipeness_GitHub | 3.494 | 184 | 3.310 | 1.421 | 758 | 495 | 636 |
| **Tổng** | **6.274** | **192** | **6.082** | **2.039** | **1.448** | **1.309** | **1.286** |

## Quy trình từ lúc nhận ảnh đến lúc có dự đoán

1. **Khảo sát trước khi chốt pipeline.** EDA kiểm tra định dạng, nhãn, lệch lớp, kích thước ảnh, dấu hiệu ảnh trùng và tín hiệu màu. So sánh hash dùng 400 ảnh × 7 phép biến đổi để tạo 2.800 cặp bản sao mô phỏng và 20.000 cặp ảnh để đối chiếu. Ở mức bắt 95% bản sao mô phỏng, pHash-256 có FPR 0,240%, pHash-64 có FPR 0,300%. Xét riêng AUC, pHash-64 lại cao hơn (0,9995 so với 0,9991). Nhóm chọn pHash-256 vì báo nhầm có thể làm mất ảnh hữu ích. Ở mục tiêu recall này, pHash-256 báo nhầm 48 lượt, ít hơn pHash-64 12 lượt. [Giải thích hai ngưỡng vận hành](01_eda.md#chon-hash) · [Bảng số liệu hash](../../notebooks/eda_output/hash_compare/hash_summary.csv)
2. **Lọc và thống nhất nhãn.** Preprocessing chỉ nhận kiểu file ảnh được hỗ trợ nằm dưới thư mục nhãn có trong bảng ánh xạ, bỏ các đường dẫn liên quan đến ảnh tăng cường, tổng hợp và `varying illumination`. Nhãn số từ 0 đến 3 đi theo thứ tự độ chín. Tăng cường bằng crop và lật của ResNet18 xảy ra sau khi chia tập và chỉ ở train.
3. **Loại bản sao và giữ dấu vết.** MD5 kiểm tra byte file giống hệt. Nhóm MD5 trùng mà xung đột nhãn bị loại toàn bộ. Với MD5 trùng cùng nhãn, giữ một file. Các ảnh pHash lệch tối đa 10/256 bit và cùng nhãn nối thành cụm, giữ đại diện có diện tích ảnh gốc lớn nhất. Còn 17 cặp gần nhau nhưng khác nhãn để kiểm tra thủ công. Số cặp và số ảnh bị loại là hai đại lượng khác nhau.
4. **Gom những ảnh phải đi cùng nhau.** Nối các cặp cách nhau tối đa 24 bit và nối các góc chụp có chung ID quả cho BananaID. Thành phần liên thông tạo 4.546 nhóm, nhóm lớn nhất có 12 ảnh. BananaID có 490 ID quả trong 1.959 ảnh giữ lại. Hai nguồn kia thiếu ID quả, nên cam kết chống rò rỉ ở đó chỉ bao phủ quan hệ mà hash phát hiện được.
5. **Chia tập trước khi huấn luyện.** Giao thức mixed lấy cả ba nguồn, cho 4.299 train, 894 val, 889 test. Giao thức external giữ riêng mọi nhóm chứa ảnh BD, thu được 3.732 train, 782 val, 755 test nội bộ và 813 ảnh BD. Tỷ lệ mục tiêu 70/15/15 áp trên phần được chia. Kích thước thật có sai số do giữ nguyên nhóm. Nhãn × nguồn dùng để phân tầng. Năm fold CV riêng của tập train dùng để chọn C trong SVM.
6. **Tạo đầu vào thống nhất.** Đệm cho vuông bằng cách lặp pixel biên, resize về 224 × 224 rồi tính mask trên kênh bão hòa S. Otsu tìm ngưỡng theo từng ảnh. Mở–đóng hình thái, lọc vùng nhỏ và lấp lỗ giúp làm sạch vùng quả. Mask có tỷ lệ ngoài khoảng 2%–95% được thay bằng toàn ảnh và đánh dấu `mask_failed`. Manifest lưu đường dẫn ảnh, mask, nhãn, nguồn, kích thước gốc, nhóm và split/fold để bốn mô hình dùng lại cùng quyết định.
7. **Huấn luyện theo hai nhánh.** SVM làm việc trên 128 × 128, trích vector cố định rồi fit bộ chuẩn hóa và bộ phân loại trong từng fold. ResNet18 nhận tensor RGB 224 × 224, lấy trọng số ImageNet làm điểm khởi đầu rồi cập nhật toàn mạng. Cả hai thử có và không có mask. C thuộc bước chọn trong **train**, còn chế độ mask và cấu hình đại diện được chọn theo **validation**.
8. **Đánh giá và lưu kết quả.** Mỗi mô hình xuất cùng nhóm cột gồm accuracy, macro precision/recall/F1, F1 từng lớp, ma trận nhầm lẫn và SD bootstrap. `compare` lọc đúng cặp (scheme, split) và khóa (model, config). ResNet18 toàn ảnh seed 42 đạt macro-F1 0,875 trên 889 ảnh test mixed và 0,592 trên 813 ảnh BD. Đây là hai lượt fit tương ứng hai giao thức. [Bảng chính trong notebook](../../notebooks/compare.ipynb) · [Diễn giải kết quả](07_so_sanh.md)

## Dùng căn cứ nào khi giải thích một con số?

| Loại căn cứ | Ví dụ cụ thể | Cách trình bày trong báo cáo |
|---|---|---|
| **Số thực đo** | 6.082 ảnh sau lọc, 17 cặp khác nhãn cần xem, macro-F1 0,875 | Ghi nguồn, tập hoặc cell và mẫu số nếu đó là tỷ lệ. |
| **Giá trị do công thức xác định** | HSV có 12³ = 1.728 chiều. HOG có 7 × 7 × 2 × 2 × 9 = 1.764 chiều. | Trình bày phép tính từ đầu vào. Số chiều là hệ quả của các tham số nhóm đặt. |
| **Mặc định API** | LinearSVC 1.6.1 mặc định C=1, loss=squared_hinge và dual=auto. Notebook giữ hai lựa chọn sau, còn C được chọn bằng CV. | Ghi phiên bản và chỉ rõ tham số nào code truyền tường minh. [LinearSVC 1.6.1](https://scikit-learn.org/1.6/modules/generated/sklearn.svm.LinearSVC.html) |
| **Kế thừa một phương pháp** | HOG học cách gom hướng gradient và chuẩn hóa theo block của Dalal & Triggs. ResNet18 dùng kiến trúc residual của He và cộng sự, triển khai và trọng số lấy qua torchvision. | Ghi chính xác phần kế thừa. Bài HOG gốc làm phát hiện người, còn cấu hình cell 16 pixel cho chuối thuộc đồ án. [Dalal & Triggs](https://www.cs.princeton.edu/courses/archive/fall13/cos429/papers/Dalal05.pdf) · [He và cộng sự](https://arxiv.org/abs/1512.03385) · [Trọng số torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) |
| **Lựa chọn được ràng buộc bởi tài nguyên** | **Nhóm xác nhận bỏ C=1 vì huấn luyện quá lâu.** Trên HSV mixed toàn ảnh, ở C=0,01 và 0,1, log ghi lần lượt 158,20 và 1.141,16 giây fit trung bình mỗi fold. | Bốn C thực chạy là 0,0001, 0,001, 0,01, 0,1. Không gán cho C=1 một số giây hoặc điểm số khi log chưa ghi. [SVM HSV, cell 23](03_svm_hsv.md#cell-23) |
| **Heuristic hoặc lựa chọn chưa được dò riêng** | 12 bin HSV, kernel elip 5 × 5, batch 64, 10 epoch. | Nêu tác dụng dự kiến, bằng chứng nhóm có và giới hạn của bằng chứng. Một giá trị hợp lý về kỹ thuật vẫn cần so thực nghiệm nếu muốn gọi là tối ưu. |

Ở mỗi chương, các tham số hiển thị như kích thước hình, độ phân giải PNG và số chữ số làm tròn được giải thích tại dòng sử dụng. Chúng ảnh hưởng cách đọc hình hoặc bảng. Các tham số làm thay đổi tập ảnh, đặc trưng, quá trình học hoặc cách tính điểm được giải thích cả ở phần phương pháp.

## Ba điểm dễ nhầm khi bảo vệ

- **78, 10 và 24 bit đo các việc khác nhau.** 78 bit là ngưỡng quan sát khi chạy bài thử đạt 95% recall trên bản sao mô phỏng. 10 bit dùng để xét loại ảnh cùng nhãn, 24 bit để gom nhóm trước khi chia tập. Trên ảnh thực khác MD5, tại 24 bit có 265 cặp, trong đó 7 cặp BananaID có ID quả khác nhau. Gom hai quả khác vào cùng split là một đánh đổi có chủ đích của quy tắc rộng hơn. [EDA](01_eda.md) · [Tiền xử lý](02_preprocessing.md)
- **SD của một cấu hình và SD giữa các seed có mẫu số khác nhau.** Một bên lấy mẫu lại các ảnh đã dự đoán, bên kia lặp huấn luyện với seed 42, 43, 44. Lấy mẫu bootstrap theo ảnh có thể đánh giá thấp độ bất định khi nhiều góc chụp thuộc cùng một quả. [Hàm bootstrap](03_svm_hsv.md#cell-9) · [Các lần huấn luyện ResNet18](06_resnet18.md)
- **Mask hợp lệ theo diện tích vẫn có thể sai biên.** Cờ lỗi chỉ xét tỷ lệ diện tích sau các bước hình thái. Ví dụ một mask dính nền nhưng vẫn chiếm 30% ảnh sẽ qua điều kiện này. Cần đọc ảnh viền đỏ và đối chiếu kết quả có/không mask nếu muốn nói về ảnh hưởng của nền. [Kiểm tra mask trong notebook](../../notebooks/preprocessing.ipynb)

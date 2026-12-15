# CS231 — Phân loại độ chín chuối

Ảnh một quả chuối → một trong 4 mức: `Unripe`, `Half_Ripe`, `Ripe`, `Overripe`.

| Mô hình | Đặc trưng + bộ phân loại | Notebook (kèm README) |
|---|---|---|
| `svm_color` | Histogram 3D màu HSV (12³ ô = 1728 chiều) + SVM tuyến tính | [`notebooks/svm_color/`](notebooks/svm_color/) |
| `svm_hog` | HOG trên ảnh xám (1764 chiều) + SVM tuyến tính | [`notebooks/svm_hog/`](notebooks/svm_hog/) |
| `svm_hog_color` | HOG + histogram 3D HSV (3492 chiều) + SVM tuyến tính | [`notebooks/svm_hog_color/`](notebooks/svm_hog_color/) |
| `resnet18` | ResNet18 tiền huấn luyện ImageNet, fine-tune + Grad-CAM | [`notebooks/resnet18/`](notebooks/resnet18/) |

Cả 4 mô hình dùng **chung** dữ liệu đã tiền xử lý, chung cách chia, chung cách đánh giá, và lưu `results.csv`
cùng định dạng, nên gộp được thành một bảng so sánh.

Hướng dẫn đọc mã theo từng cell và dòng, từ nguồn ảnh đến lý do chọn tham số: [Tài liệu CS231](docs/giai_thich_code/README.md).

## Nguồn dữ liệu

Nhóm khảo sát ảnh gốc của bài toán độ chín từ ba nguồn dưới đây (CC BY 4.0).
EDA đọc hai bộ đầu từ Kaggle và tải ảnh thật của bộ thứ ba từ GitHub.
Tiền xử lý dùng ba bản trên Kaggle, bỏ ảnh tăng cường và ảnh tổng hợp.

| Tên trong code | Dataset gốc (Mendeley) | Bản trên Kaggle | Ảnh độ chín gốc | Nhãn gốc → nhãn chung |
|---|---|---|---|---|
| `BananaID` | Mutrofin, S., Fatichah, C., Yuniarti, A., & Setiawan, E. (2025). *BananaID: An image dataset of banana varieties and ripeness stages in Indonesia designed for classification* (V1). [doi:10.17632/h6n5srjjyw.1](https://data.mendeley.com/datasets/h6n5srjjyw) | `anhnguyen7508/bananaid` | 1.960 (Unripe 408, Half-ripe 488, Ripe 616, Overripe 448); 384×256 JPG, chụp DSLR ở Surabaya, Indonesia | giữ nguyên |
| `BananaImageBD` | Ferdaus, M. H., Prito, R. H., Rasel, A. A. S. R., Ahmed, M., Saykot, M. J. H., Shanta, S. S., Akter, S., Das, A. C., Islam, M. M., Hasan, M., & Ali, S. (2024). *BananaImageBD: A Comprehensive Image Dataset of Common Banana Varieties with Different Ripeness Stages in Bangladesh* (V2). [doi:10.17632/ptfscwtnyz.2](https://data.mendeley.com/datasets/ptfscwtnyz) | `anhnguyen7508/bananaimagebd` | 820 (Green 212, Semi-ripe 204, Ripe 201, Overripe 203); 819 ảnh 256×256, một ảnh 223×246 | Green → Unripe, Semi-ripe → Half_Ripe |
| `BananaRipeness_GitHub` | Chuquimarca Jimenez, L. E., Vintimilla, B., & Velastin, S. (2023). *Banana Ripeness Images Datasets* (V1). [doi:10.17632/66kjghpjgy.1](https://data.mendeley.com/datasets/66kjghpjgy/1). Trang Mendeley chỉ có metadata, ảnh lấy từ [github.com/luischuquim/BananaRipeness](https://github.com/luischuquim/BananaRipeness). | `kimlunl/bananaripeness-github` | 3.495 ảnh thật (chuối Cavendish); bỏ 161.280 ảnh tổng hợp | Class A–D → Unripe, Half_Ripe, Ripe, Overripe (**xấp xỉ**) |

Bài báo đi kèm dataset thứ 3: Chuquimarca, L. E., Vintimilla, B. X., & Velastin, S. A. (2023). Banana Ripeness Level
Classification Using a Simple CNN Model Trained with Real and Synthetic Datasets. *VISIGRAPP 2023 — VISAPP*, 536–543.
doi:10.5220/0011654600003417.

Lưu ý khi báo cáo:
- Ánh xạ nhãn giữa 3 dataset là **xấp xỉ**, nhất là Class A–D của dataset thứ 3 (`LABEL_MAP` trong notebook `preprocessing`).
- "Chia theo nhóm" = nhóm ảnh gần trùng (pHash) **cộng** 4 góc chụp của cùng 1 quả với BananaID (ID quả lấy từ tên
  file `<Giống>_<Nhãn>_<Góc>_<ID>`, 490 quả × 4 góc; cột `fruit_id` trong manifest). BananaImageBD và
  BananaRipeness_GitHub không có ID quả nên chỉ tách được ảnh gần trùng, không đảm bảo tách theo quả.

## Kết quả khảo sát dữ liệu

[EDA](notebooks/eda.ipynb) đọc được **6.275 ảnh**. [Tiền xử lý](notebooks/preprocessing.ipynb) đọc **6.274 ảnh**
vì bản GitHub gắn trên Kaggle có 3.494 ảnh được quét, ít hơn một ảnh so với lần EDA. Chưa xác định được tệp chênh lệch.
Sau khi lọc 192 ảnh, nhóm chia **6.082 ảnh thuộc 4.546 nhóm** để huấn luyện và đánh giá.

| Nguồn | Ảnh hợp lệ trong EDA | Ảnh đủ đặc trưng cho ANOVA | Đặc trưng đứng đầu trong nguồn | Điểm F |
|---|---:|---:|---|---:|
| [BananaID](notebooks/eda_output/BananaID/feature_separability.csv) | 1.960 | 1.960 | `hue_mean` | 1.503,24 |
| [BananaImageBD](notebooks/eda_output/BananaImageBD/feature_separability.csv) | 820 | 819 | `green_frac` | 587,58 |
| [BananaRipeness_GitHub](notebooks/eda_output/BananaRipeness_GitHub/feature_separability.csv) | 3.495 | 3.495 | `green_frac` | 2.032,75 |

Ở cả ba nguồn, `hue_mean` và `green_frac` có điểm F cao hơn từng kênh R, G, B trung bình. Đây là cơ sở thử
histogram HSV cho phân loại. Để kết luận HSV tốt hơn RGB cần so sánh trực tiếp hai histogram.
[Xem điểm F và Fisher score từng cặp lớp](docs/giai_thich_code/01_eda.md#fisher-hsv).

[Đối chiếu EDA với các tham số tiền xử lý](docs/giai_thich_code/02_preprocessing.md#bang-chung-eda) để phân biệt
các ngưỡng đã khảo sát và các lựa chọn chưa có thí nghiệm đối chứng.

Cột `unique sau dedup` trong [bảng EDA](notebooks/eda_output/so_sanh_dataset.csv) đếm các nhóm nối bằng dHash-64 ≤ 6 bit.
Số ảnh sau lọc lấy từ tiền xử lý.

### Vì sao chọn pHash-256?

Nếu coi nhầm hai ảnh khác nhau là bản sao, bước lọc có thể bỏ mất ảnh hữu ích. Vì vậy nhóm so
[sáu hàm hash](notebooks/eda_output/hash_compare/hash_summary.csv) theo tỷ lệ báo nhầm (FPR) ở cùng mục tiêu
phát hiện 95% bản sao mô phỏng. **pHash-256 có FPR thấp nhất** với 48/20.000 lượt đối chứng (0,240%),
so với 60/20.000 (0,300%) của pHash-64. Xét trên toàn bộ các ngưỡng, pHash-64 dẫn đầu về AUC (0,9995 so với 0,9991).

Mốc 78 bit của pHash-256 dùng để so sánh. Trên ảnh thật, mốc này nối 11.478 cặp khác MD5, trong đó 6.428 cặp
BananaID có ID quả khác nhau. Nhóm dùng **≤ 10 bit và cùng nhãn để lọc**, **≤ 24 bit để gom nhóm**.
Cả hai ngưỡng đều bỏ sót 400/400 bản sao bị cắt viền 5%. Nhóm dùng thêm ID quả để giữ các góc chụp BananaID cùng tập.
[Xem cách chọn ngưỡng và giới hạn](docs/giai_thich_code/01_eda.md#chon-hash).

## Cấu trúc

**Giải thích chi tiết mọi notebook** (làm gì, vì sao, ý nghĩa các con số, đổi tham số thì sao):
[`notebooks/README.md`](notebooks/README.md).

```
notebooks/
  README.md              giải thích chi tiết từng notebook cho cả nhóm
  preprocessing.ipynb    thu thập → loại trùng → gom nhóm → chia tập → mask Otsu → ảnh + manifest.csv
                         (chạy 1 lần cho cả nhóm → Kaggle Dataset dùng chung)
  svm_color/             svm_color.ipynb + README.md       histogram màu HSV + SVM
  svm_hog/               svm_hog.ipynb + README.md         HOG + SVM
  svm_hog_color/         svm_hog_color.ipynb + README.md   HOG + màu + SVM
  resnet18/              resnet18.ipynb + README.md    ResNet18 fine-tune + Grad-CAM
  compare.ipynb          gộp results.csv của 4 mô hình → bảng cho slide
  eda.ipynb              khảo sát dữ liệu, so sánh 6 hàm hash và kiểm tra ngưỡng pHash-256
  eda_output/            bảng, biểu đồ, báo cáo từng nguồn và kết quả so sánh hash
```

**Mọi code nằm trong notebook**, không có file `.py` riêng: mỗi notebook tự chứa hàm nó cần. Phần đọc ảnh và đánh
giá (mục *Hàm dùng chung*) giống hệt nhau ở mọi notebook mô hình, nên `results.csv` có cùng định dạng; sửa phần này
thì sửa ở mọi notebook. **Tham số ghi ở đầu mỗi notebook** (biến viết hoa), không có file cấu hình riêng.
Các notebook mô hình có cùng bố cục: tham số → hàm dùng chung → đọc dữ liệu → đặc trưng → huấn luyện → kết quả →
cấu hình tốt nhất theo val → phân tích lỗi.

## Chạy trên Kaggle

Mỗi notebook: tạo notebook mới trên Kaggle, **File → Import Notebook** → chọn file `.ipynb`, Add Input, sửa đường dẫn ở
mục *Tham số*, Run All. ResNet18 cần Internet để tải trọng số ImageNet.

Có thể chạy `eda.ipynb` riêng để tái lập khảo sát. Với `MODE = 'all'`, thêm BananaID và BananaImageBD,
bật Internet để tải ảnh GitHub hoặc điền `dir` trỏ tới thư mục ảnh thật đã gắn sẵn.
[Xem hướng dẫn đọc đầu ra](notebooks/eda_output/README.md).

1. **`preprocessing.ipynb`** (1 lần cho cả nhóm): Add Input 3 dataset ở bảng trên, điền `DATASET_DIRS`, Run All.
   Save Version → tab Output → **New Dataset** (vd. `banana-preprocessed`).
   Khi thay đổi quy tắc lọc hoặc chia nhóm, chạy lại tiền xử lý và cả bốn mô hình.
2. **Notebook mô hình** (`svm_color`, `svm_hog`, `svm_hog_color`, `resnet18`): Add Input = dataset ở bước 1,
   điền `DATA_DIR` = thư mục chứa `manifest.csv`, Run All, Save Version. Mỗi notebook lưu `results.csv`.
   ResNet18 cần GPU. Chi tiết trong README của từng notebook.
3. **`compare.ipynb`**: Add Input = output của các notebook mô hình, điền `RESULT_FILES`, Run All.

## Nhánh SVM

3 notebook SVM có cùng bố cục và cùng cách huấn luyện, chỉ khác nhau ở các khối đặc trưng được ghép
(mỗi notebook chỉ chứa code của các khối nó dùng):

| Mô hình | Khối đặc trưng | Số chiều | Trả lời câu hỏi |
|---|---|---|---|
| `svm_color` | histogram 3D HSV | 1728 | Chỉ màu thì được bao nhiêu? |
| `svm_hog` | HOG (ảnh xám) | 1764 | Chỉ hình dạng / kết cấu thì được bao nhiêu? |
| `svm_hog_color` | HOG + histogram 3D HSV | 3492 | Ghép màu và hình dạng có tốt hơn từng loại? |

- **Bộ phân loại:** SVM tuyến tính, tức soft-margin SVM tìm siêu phẳng w·x + b với margin lớn nhất (squared hinge loss,
  mặc định của scikit-learn).
  Dùng `LinearSVC` (liblinear) thay vì `SVC(kernel="linear")` (libsvm): cùng mô hình, nhưng liblinear làm việc
  trực tiếp với w, không cần ma trận kernel giữa từng cặp ảnh, nên nhanh hơn nhiều. 4 lớp → one-vs-rest.
- **Pipeline:** `StandardScaler` → `BlockWeights` (chỉ ở `svm_hog_color`) →
  `LinearSVC(class_weight="balanced")` (loss, dual theo mặc định của scikit-learn). `BlockWeights` nhân cột của khối b với `sqrt(D / (k · d_b))` (D = tổng số chiều, k = số khối, d_b = số chiều khối b)
  để cân bằng thang đo hai khối. Mức đóng góp vào dự đoán còn phụ thuộc hệ số SVM học được.
- **Chọn tham số:** `GridSearchCV` chọn `C ∈ {0.0001, 0.001, 0.01, 0.1}` (nhóm loại `C=1` vì thời gian huấn luyện quá lâu).
  `best_at_edge = True` khi C tốt nhất nằm ở mép lưới; `converged = False` khi chạm `MAX_ITER`.
  `PARAM_GRID` và `MAX_ITER` ở mục *Tham số* của từng notebook.
- **Mask:** mỗi notebook train cả có mask (chỉ pixel vỏ chuối) và không mask (cả ảnh) và in bảng so sánh;
  `compare` có bảng tương tự cho cả 4 mô hình (gồm ResNet18). HOG chỉ tính trên ảnh xám.
- **Chạy:** trên Kaggle, CPU là đủ (SVM của scikit-learn không dùng GPU).

## Cách làm

**Tiền xử lý** (notebook `preprocessing`):
1. Thu thập ảnh, nhãn = tên thư mục cha (ánh xạ về 4 lớp), bỏ thư mục augmented / synthetic.
2. Loại trùng: MD5 trùng khác nhãn → bỏ cả nhóm; MD5 trùng cùng nhãn → giữ 1;
   pHash 256 bit khác ≤ 10 bit cùng nhãn → giữ ảnh lớn nhất; gần giống nhưng khác nhãn → chỉ ghi ra để xem tay.
3. Gom nhóm: ảnh khác ≤ 24 bit (bất kể nhãn) cùng nhóm, và 4 góc chụp của cùng 1 quả BananaID cùng nhóm;
   kiểm tra mỗi nhóm, MD5 và ID quả đã biết chỉ thuộc một tập trong từng cách chia.
4. Chia theo nhóm, phân tầng theo (nhãn × dataset):
   - `mixed`: train / val / test = 70 / 15 / 15 % trên cả 3 dataset (tham số `SPLIT_RATIO`);
   - `external`: BananaImageBD làm tập **kiểm định ngoài**, 2 dataset còn lại chia như trên;
   - 5 fold CV theo nhóm trên tập train (`cv_fold_*`) để chọn tham số.
5. Ảnh: pad vuông (lặp pixel biên) → 224×224; mask Otsu trên kênh S (HSV).

**Chọn tham số:** GridSearchCV 5 fold theo nhóm **chỉ trên tập train**, scoring macro-F1.
Cấu hình tốt nhất của mỗi mô hình chọn theo **val**, không theo test.
**Độ lệch chuẩn:** bootstrap 1000 lần trên tập đánh giá (ResNet: thêm std giữa 3 seed).

**`results.csv`** (mọi notebook mô hình, hàm `evaluate` ở mục *Hàm dùng chung*): 1 dòng = (mô hình, cấu hình, cách chia, tập đánh giá),
cột `model, config, scheme, split, n, accuracy, precision_macro, recall_macro, f1_macro`, các cột `*_std`,
`f1_<lớp>`, `cm` (ma trận nhầm lẫn JSON).

## Công trình liên quan về phân loại độ chín chuối

Các bài báo có cách làm tương tự các mô hình của nhóm (chi tiết so sánh trong README của từng notebook):

| Mô hình của nhóm | Bài báo có cách làm tương tự |
|---|---|
| `svm_color` (màu + SVM) | [R1] Mendoza & Aguilera (2004); [R2] Mazen & Nashat (2019); [R3] Zhu & Spachos (2021) |
| `svm_hog`, `svm_hog_color` (HOG, HOG + màu + SVM) | [R4] Zhuang et al. (2019) |
| `resnet18` (CNN, học chuyển giao) | [R5] Saranya et al. (2021); [R6] Chuquimarca et al. (2023) |
| Tổng quan | [R7] Baglat et al. (2023) |

- [R1] Mendoza, F., & Aguilera, J. M. (2004). Application of image analysis for classification of ripening bananas. *Journal of Food Science*, 69(9), E471–E477.
- [R2] Mazen, F. M. A., & Nashat, A. A. (2019). Ripeness classification of bananas using an artificial neural network. *Arabian Journal for Science and Engineering*, 44(8), 6901–6910. doi:10.1007/s13369-018-03695-5
- [R3] Zhu, L., & Spachos, P. (2021). Support vector machine and YOLO for a mobile food grading system. *Internet of Things*, 100359. doi:10.1016/j.iot.2021.100359 (arXiv:2101.01418)
- [R4] Zhuang, J., Hou, C., Tang, Y., He, Y., Guo, Q., Miao, A., Zhong, Z., & Luo, S. (2019). Assessment of external properties for identifying banana fruit maturity stages using optical imaging techniques. *Sensors*, 19(13), 2910. doi:10.3390/s19132910
- [R5] Saranya, N., Srinivasan, K., & Pravin Kumar, S. K. (2021). Banana ripeness stage identification: a deep learning approach. *Journal of Ambient Intelligence and Humanized Computing*. doi:10.1007/s12652-021-03267-w
- [R6] Chuquimarca, L. E., Vintimilla, B. X., & Velastin, S. A. (2023). Banana ripeness level classification using a simple CNN model trained with real and synthetic datasets. *VISIGRAPP 2023 — VISAPP*, 536–543. doi:10.5220/0011654600003417
- [R7] Baglat, P., Hayat, A., Mendonça, F., Gupta, A., Mostafa, S. S., & Morgado-Dias, F. (2023). Non-destructive banana ripeness detection using shallow and deep learning: A systematic review. *Sensors*, 23(2), 738. doi:10.3390/s23020738

## Tài liệu tham khảo (phương pháp và code)

Code trong repo do nhóm tự viết, dựa trên notebook EDA (`notebooks/eda.ipynb`) và notebook tiền xử lý cũ của nhóm.
Các phương pháp lấy từ những nguồn sau:

| Bước | Phương pháp | Nguồn | File |
|---|---|---|---|
| Loại trùng, gom nhóm ảnh gần trùng | pHash (perceptual hash, DCT) 16×16 = 256 bit, khoảng cách Hamming; ≤ 10 bit loại trùng, ≤ 24 bit gom nhóm | [22], [24] | `notebooks/preprocessing.ipynb` |
| Chọn hàm hash | Trong 6 cấu hình, pHash-256 có FPR thấp nhất ở mục tiêu recall 95%. [Kiểm tra riêng các ngưỡng 10 và 24 bit](notebooks/eda_output/hash_compare/phash256_operating_thresholds.csv) | [3], [22], [23] | `notebooks/eda.ipynb` mục 10 |
| Chia tập | Chia theo nhóm, phân tầng theo (nhãn × dataset); 5 fold CV trên train | [9] (`StratifiedGroupKFold`) | `notebooks/preprocessing.ipynb` |
| Đưa ảnh về 224×224 | Pad vuông bằng lặp pixel biên + resize INTER_AREA | [10] | `notebooks/preprocessing.ipynb` |
| Tách nền | Ngưỡng Otsu trên kênh S của HSV (`cv2.threshold` + `THRESH_OTSU`), mở/đóng hình thái học, giữ thành phần liên thông lớn, lấp lỗ (`scipy.ndimage.binary_fill_holes`). Cơ sở toán học: `notebooks/README.md` mục 3.2, bước 6 | [1], [2], [4], [10], [15], [16], [17] | `notebooks/preprocessing.ipynb` |
| Đặc trưng màu | Đổi sang HSV; histogram 3D H × S × V (12³ ô) | [2] | `notebooks/svm_color/`, `svm_hog_color/` |
| Phân loại | SVM tuyến tính (`LinearSVC` / liblinear, squared hinge loss mặc định, one-vs-rest), ghép khối có cân bằng; chọn C bằng GridSearchCV theo fold nhóm, scoring macro-F1. So sánh `LinearSVC` với `SVC(kernel="linear")`, OvR với OvO: `notebooks/README.md` mục 4.4 | [5], [9], [18], [19], [20], [21] | 3 notebook `svm_*` |
| Đặc trưng HOG | Histogram of Oriented Gradients (`skimage.feature.hog`) trên ảnh xám | [6], [11] | `notebooks/svm_hog/`, `svm_hog_color/` |
| CNN | ResNet18 tiền huấn luyện ImageNet, fine-tune | [7], [13], [12] | `notebooks/resnet18/` |
| Giải thích | Grad-CAM | [8] | `notebooks/resnet18/` |
| Đánh giá | accuracy, precision / recall / F1 macro, ma trận nhầm lẫn; độ lệch chuẩn bootstrap | [14], [9] | mục *Hàm dùng chung* của mọi notebook mô hình |

1. Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 62–66. doi:10.1109/TSMC.1979.4310076
2. Smith, A. R. (1978). Color gamut transform pairs. *ACM SIGGRAPH Computer Graphics*, 12(3), 12–19. (không gian màu HSV)
3. Krawetz, N. (2013). *Kind of Like That*. The Hacker Factor Blog. https://www.hackerfactor.com/blog/index.php?/archives/529-Kind-of-Like-That.html (dHash)
4. Gonzalez, R. C., & Woods, R. E. (2018). *Digital Image Processing* (4th ed.). Pearson. (lọc Gauss, hình thái học, thành phần liên thông)
5. Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297.
6. Dalal, N., & Triggs, B. (2005). Histograms of oriented gradients for human detection. *CVPR 2005*, 886–893.
7. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR 2016*, 770–778.
8. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV 2017*, 618–626.
9. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
10. Bradski, G. (2000). The OpenCV Library. *Dr. Dobb's Journal of Software Tools*.
11. van der Walt, S., et al. (2014). scikit-image: image processing in Python. *PeerJ*, 2, e453.
12. Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *NeurIPS 2019*. (PyTorch, torchvision)
13. Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. *CVPR 2009*.
14. Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
15. Sezgin, M., & Sankur, B. (2004). Survey over image thresholding techniques and quantitative performance evaluation. *Journal of Electronic Imaging*, 13(1), 146–165. doi:10.1117/1.1631315 (khảo sát và so sánh các phương pháp ngưỡng, gồm Otsu; ưu / nhược điểm)
16. Serra, J. (1982). *Image Analysis and Mathematical Morphology*. Academic Press. (phép mở / đóng hình thái học)
17. Virtanen, P., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods*, 17, 261–272. doi:10.1038/s41592-019-0686-2 (`scipy.ndimage.binary_fill_holes`)
18. Fan, R.-E., Chang, K.-W., Hsieh, C.-J., Wang, X.-R., & Lin, C.-J. (2008). LIBLINEAR: A library for large linear classification. *Journal of Machine Learning Research*, 9, 1871–1874. (`LinearSVC`)
19. Chang, C.-C., & Lin, C.-J. (2011). LIBSVM: A library for support vector machines. *ACM Transactions on Intelligent Systems and Technology*, 2(3), 27. doi:10.1145/1961189.1961199 (`SVC`)
20. Hsieh, C.-J., Chang, K.-W., Lin, C.-J., Keerthi, S. S., & Sundararajan, S. (2008). A dual coordinate descent method for large-scale linear SVM. *ICML 2008*, 408–415. (thuật toán giải của liblinear)
21. Hsu, C.-W., & Lin, C.-J. (2002). A comparison of methods for multiclass support vector machines. *IEEE Transactions on Neural Networks*, 13(2), 415–425. doi:10.1109/72.991427 (one-vs-rest, one-vs-one)
22. Krawetz, N. (2011). *Looks Like It*. The Hacker Factor Blog. https://www.hackerfactor.com/blog/index.php?/archives/432-Looks-Like-It.html (aHash, pHash)
23. Zauner, C. (2010). *Implementation and Benchmarking of Perceptual Image Hash Functions*. Master's thesis, Upper Austria University of Applied Sciences, Hagenberg. (so sánh các hàm hash cảm nhận)
24. Ahmed, N., Natarajan, T., & Rao, K. R. (1974). Discrete cosine transform. *IEEE Transactions on Computers*, C-23(1), 90–93. doi:10.1109/T-C.1974.223784 (DCT, nền của pHash)
# CS231 — Phân loại độ chín chuối

Ảnh một quả chuối → một trong 4 mức: `Unripe`, `Half_Ripe`, `Ripe`, `Overripe`.

| Mô hình | Đặc trưng + bộ phân loại | Notebook (kèm README) |
|---|---|---|
| `svm_color` | Histogram màu RGB + 6 thống kê (66 chiều) + SVM tuyến tính / RBF | [`notebooks/svm_color/`](notebooks/svm_color/) |
| `hog_svm` | HOG (ảnh xám hoặc màu, 1764 chiều) + SVM tuyến tính / RBF | [`notebooks/hog_svm/`](notebooks/hog_svm/) |
| `resnet18` | ResNet18 tiền huấn luyện ImageNet, fine-tune + Grad-CAM | [`notebooks/resnet18/`](notebooks/resnet18/) |

Cả 3 mô hình dùng **chung** dữ liệu đã tiền xử lý, chung cách chia, chung cách đánh giá, và lưu `results.csv`
cùng định dạng, nên gộp được thành một bảng so sánh.

## Nguồn dữ liệu

Ba dataset tham khảo từ Mendeley Data (cùng giấy phép **CC BY 4.0**). Nhóm dùng bản sao trên Kaggle để chạy,
**chỉ lấy ảnh gốc** của phần độ chín; bỏ ảnh tăng cường (augmented) và ảnh tổng hợp (synthetic).

| Tên trong code | Dataset gốc (Mendeley) | Bản trên Kaggle | Ảnh độ chín gốc | Nhãn gốc → nhãn chung |
|---|---|---|---|---|
| `BananaID` | Mutrofin, S., Fatichah, C., Yuniarti, A., & Setiawan, E. (2025). *BananaID: An image dataset of banana varieties and ripeness stages in Indonesia designed for classification* (V1). [doi:10.17632/h6n5srjjyw.1](https://data.mendeley.com/datasets/h6n5srjjyw) | `anhnguyen7508/bananaid` | 1.960 (Unripe 408, Half-ripe 488, Ripe 616, Overripe 448); 384×256 JPG, chụp DSLR ở Surabaya, Indonesia | giữ nguyên |
| `BananaImageBD` | Ferdaus, M. H., Prito, R. H., Rasel, A. A. S. R., Ahmed, M., Saykot, M. J. H., Shanta, S. S., Akter, S., Das, A. C., Islam, M. M., Hasan, M., & Ali, S. (2024). *BananaImageBD: A Comprehensive Image Dataset of Common Banana Varieties with Different Ripeness Stages in Bangladesh* (V2). [doi:10.17632/ptfscwtnyz.2](https://data.mendeley.com/datasets/ptfscwtnyz) | `anhnguyen7508/bananaimagebd` | 820 (Green 212, Semi-ripe 204, Ripe 201, Overripe 203); 256×256 JPEG, chụp điện thoại | Green → Unripe, Semi-ripe → Half_Ripe |
| `BananaRipeness_GitHub` | Chuquimarca Jimenez, L. E., Vintimilla, B., & Velastin, S. (2023). *Banana Ripeness Images Datasets* (V1). [doi:10.17632/66kjghpjgy.1](https://data.mendeley.com/datasets/66kjghpjgy/1). Trang Mendeley chỉ có metadata, ảnh lấy từ [github.com/luischuquim/BananaRipeness](https://github.com/luischuquim/BananaRipeness). | `kimlunl/bananaripeness-github` | 3.495 ảnh thật (chuối Cavendish); bỏ 161.280 ảnh tổng hợp | Class A–D → Unripe, Half_Ripe, Ripe, Overripe (**xấp xỉ**) |

Bài báo đi kèm dataset thứ 3: Chuquimarca, L. E., Vintimilla, B. X., & Velastin, S. A. (2023). Banana Ripeness Level
Classification Using a Simple CNN Model Trained with Real and Synthetic Datasets. *VISIGRAPP 2023 — VISAPP*, 536–543.
doi:10.5220/0011654600003417.

Lưu ý khi báo cáo:
- Ánh xạ nhãn giữa 3 dataset là **xấp xỉ**, nhất là Class A–D của dataset thứ 3 (`LABEL_MAP` trong `src/preprocess.py`).
- "Chia theo nhóm" = nhóm ảnh gần trùng (dHash) **cộng** 4 góc chụp của cùng 1 quả với BananaID (ID quả lấy từ tên
  file `<Giống>_<Nhãn>_<Góc>_<ID>`, 490 quả × 4 góc; cột `fruit_id` trong manifest). BananaImageBD và
  BananaRipeness_GitHub không có ID quả nên chỉ tách được ảnh gần trùng, không đảm bảo tách theo quả.

## Cấu trúc

```
src/
  preprocess.py     thu thập → loại trùng → gom nhóm → chia tập → mask Otsu → lưu ảnh + manifest.csv
  features.py       đặc trưng màu 66 chiều (histogram 16 bin + 6 thống kê, mỗi kênh)
  evaluate.py       độ đo, std bootstrap, ma trận nhầm lẫn, định dạng results.csv chung
notebooks/
  preprocessing.ipynb    chạy 1 lần cho cả nhóm → Kaggle Dataset dùng chung
  svm_color/             svm_color.ipynb + README.md   histogram màu + SVM
  hog_svm/               hog_svm.ipynb + README.md     HOG + SVM
  resnet18/              resnet18.ipynb + README.md    ResNet18 fine-tune + Grad-CAM
  compare.ipynb          gộp results.csv của 3 mô hình → bảng cho slide
  eda.ipynb              khám phá dữ liệu ban đầu
```

Code trong `src/` chỉ là các hàm dùng chung (đọc dữ liệu, đặc trưng màu, đánh giá). **Tham số ghi ở đầu mỗi notebook**
(biến viết hoa), không có file cấu hình riêng. Phần huấn luyện viết thẳng trong notebook. 3 notebook mô hình có cùng
bố cục: tham số → đọc dữ liệu → đặc trưng → huấn luyện → kết quả → cấu hình tốt nhất theo val → phân tích lỗi.

## Chạy trên Kaggle

Cell đầu của mỗi notebook clone code từ GitHub (cần bật **Settings → Internet = On**):

```python
!rm -rf /tmp/code
!git clone -q --depth 1 -b simplify https://github.com/LuanLuKim/cs231-banana-ripeness.git /tmp/code
import sys
sys.path.insert(0, "/tmp/code")
```

Sửa code → push lên GitHub → chạy lại cell này là dùng code mới (cell tự xoá module cũ, không cần restart).

1. **`preprocessing.ipynb`** (1 lần cho cả nhóm): Add Input 3 dataset ở bảng trên, điền `DATASET_DIRS`, Run All.
   Save Version → tab Output → **New Dataset** (vd. `banana-preprocessed`).
   **Sau khi đổi sang chia theo quả (BananaID), cần chạy lại preprocessing rồi chạy lại cả 3 mô hình.**
2. **Notebook mô hình** (`svm_color`, `hog_svm`, `resnet18`): Add Input = dataset ở bước 1,
   điền `DATA_DIR` = thư mục chứa `manifest.csv`, Run All, Save Version. Mỗi notebook lưu `results.csv`.
   ResNet18 cần GPU. Chi tiết trong README của từng notebook.
3. **`compare.ipynb`**: Add Input = output của các notebook mô hình, điền `RESULT_FILES`, Run All.

## Cách làm

**Tiền xử lý** (`src/preprocess.py`):
1. Thu thập ảnh, nhãn = tên thư mục cha (ánh xạ về 4 lớp), bỏ thư mục augmented / synthetic.
2. Loại trùng: MD5 trùng khác nhãn → bỏ cả hai; MD5 trùng cùng nhãn → giữ 1;
   dHash 256 bit khác ≤ 6 bit cùng nhãn → giữ ảnh lớn nhất; gần giống nhưng khác nhãn → chỉ ghi ra để xem tay.
3. Gom nhóm: ảnh khác ≤ 16 bit (bất kể nhãn) cùng nhóm, và 4 góc chụp của cùng 1 quả BananaID cùng nhóm;
   cả nhóm luôn nằm cùng 1 tập → không rò rỉ (có assert: không nhóm / MD5 / quả nào nằm ở 2 tập).
4. Chia theo nhóm, phân tầng theo (nhãn × dataset):
   - `mixed`: train ~5/7, val ~1/7, test ~1/7 trên cả 3 dataset;
   - `external`: BananaImageBD làm tập **kiểm định ngoài**, 2 dataset còn lại chia như trên;
   - 5 fold CV theo nhóm trên tập train (`cv_fold_*`) để chọn tham số.
5. Ảnh: pad vuông (lặp pixel biên) → 224×224; mask Otsu trên kênh S (HSV).

**Chọn tham số:** GridSearchCV 5 fold theo nhóm **chỉ trên tập train**, scoring macro-F1.
Cấu hình tốt nhất của mỗi mô hình chọn theo **val**, không theo test.
**Độ lệch chuẩn:** bootstrap 1000 lần trên tập đánh giá (ResNet: thêm std giữa 3 seed).

**`results.csv`** (mọi notebook mô hình, xem `src/evaluate.py`): 1 dòng = (mô hình, cấu hình, cách chia, tập đánh giá),
cột `model, config, scheme, split, n, accuracy, precision_macro, recall_macro, f1_macro`, các cột `*_std`,
`f1_<lớp>`, `cm` (ma trận nhầm lẫn JSON).

## Công trình liên quan về phân loại độ chín chuối

Các bài báo có cách làm tương tự 3 mô hình của nhóm (chi tiết so sánh trong README của từng notebook):

| Mô hình của nhóm | Bài báo có cách làm tương tự |
|---|---|
| `svm_color` (màu + SVM) | [R1] Mendoza & Aguilera (2004); [R2] Mazen & Nashat (2019); [R3] Zhu & Spachos (2021) |
| `hog_svm` (HOG + SVM) | [R4] Zhuang et al. (2019) |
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
| Loại trùng, gom nhóm ảnh gần trùng | dHash (difference hash) 16×16 = 256 bit, khoảng cách Hamming | [3] | `src/preprocess.py` |
| Chia tập | Chia theo nhóm, phân tầng theo (nhãn × dataset); 5 fold CV trên train | [9] (`StratifiedGroupKFold`) | `src/preprocess.py` |
| Đưa ảnh về 224×224 | Pad vuông bằng lặp pixel biên + resize INTER_AREA | [10] | `src/preprocess.py` |
| Tách nền | Ngưỡng Otsu trên kênh S của HSV, mở/đóng hình thái học, giữ thành phần liên thông lớn, lấp lỗ | [1], [2], [10] | `src/preprocess.py` |
| Đặc trưng màu | Histogram từng kênh RGB + mô-men thống kê của histogram (mean, std, skewness, energy, smoothness, entropy) | [4], [2] | `src/features.py` |
| Phân loại | SVM tuyến tính / RBF; chọn tham số bằng GridSearchCV theo fold nhóm, scoring macro-F1 | [5], [9] | `notebooks/svm_color/`, `notebooks/hog_svm/` |
| Đặc trưng HOG | Histogram of Oriented Gradients (`skimage.feature.hog`) | [6], [11] | `notebooks/hog_svm/` |
| CNN | ResNet18 tiền huấn luyện ImageNet, fine-tune | [7], [13], [12] | `notebooks/resnet18/` |
| Giải thích | Grad-CAM | [8] | `notebooks/resnet18/` |
| Đánh giá | accuracy, precision / recall / F1 macro, ma trận nhầm lẫn; độ lệch chuẩn bootstrap | [14], [9] | `src/evaluate.py` |

1. Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 62–66.
2. Smith, A. R. (1978). Color gamut transform pairs. *ACM SIGGRAPH Computer Graphics*, 12(3), 12–19. (không gian màu HSV)
3. Krawetz, N. (2013). *Kind of Like That*. The Hacker Factor Blog. https://www.hackerfactor.com/blog/index.php?/archives/529-Kind-of-Like-That.html (dHash)
4. Gonzalez, R. C., & Woods, R. E. (2018). *Digital Image Processing* (4th ed.). Pearson. (mô tả kết cấu bằng mô-men thống kê của histogram)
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

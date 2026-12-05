# 2DNLMeKGSA + Fuzzy Entropy untuk Multilevel Image Thresholding pada BSDS500

Eksperimen *full factorial* (**3 representasi histogram × 4 fungsi objektif = 12 kombinasi**) menggunakan optimizer **`eKGSA`** untuk segmentasi citra *multilevel thresholding* ($k \in \{2, 3, 4, 5\}$, 10 *runs*) pada dataset **BSDS500** (`test` set 200 citra), mengevaluasi **12 metrik** (`BDE`, `PRI`, `VoI`, `GCE`, `SSIM`, `FSIM`, `RMSE`, `PSNR`, `NCC`, `AD`, `MD`, `NAE`) dan uji statistik non-parametrik Wilcoxon.

## Quick Start

```bash
pip install -r requirements.txt
python run_bsds500.py --k 2 3 4 5 --runs 10
```

Hasil per citra disimpan di `results/per_image_test/` (otomatis *resume* jika terhenti) lalu digabung ke `results/bsds500_test_10runs.csv`. Buka `notebook/main.ipynb` untuk analisis tabel rekap, uji Wilcoxon, dan ekspor 6 gambar paper (`results/figures/`, 300 dpi).

---

## References & Related Works (Tinjauan Pustaka)

### 1. Referensi Utama & Sumber Kode (`papers/` & `source_code/`)

* **[1.2DNLMeKGSA.pdf]** Mittal, H., & Saraswat, M. (2018). An optimum multi-level image thresholding segmentation using non-local means 2D histogram and exponential Kbest gravitational search algorithm. *Engineering Applications of Artificial Intelligence, 71*, 226–235. https://doi.org/10.1016/j.engappai.2018.03.001
* **[2.MTIS-FuzzyEntropy.pdf]** Alwerfali, H. S. N., Al-qaness, M. A. A., Abd Elaziz, M., Ewees, A. A., Oliva, D., & Lu, S. (2020). Multi-level image thresholding based on modified spherical search optimizer and fuzzy entropy. *Entropy, 22*(3), 328. https://doi.org/10.3390/e22030328
* **[3.MTIS-FuzzyEntropy-with-Code.pdf]** Sarkar, S., Paul, S., Burman, R., Das, S., & Chaudhuri, S. S. (2014). A fuzzy entropy based multi-level image thresholding using differential evolution. In *Swarm, Evolutionary, and Memetic Computing (SEMCCO 2014)*, LNCS 8947 (pp. 386–395). Springer. https://doi.org/10.1007/978-3-319-20294-5_34
* **[4.MTIS-FastOtsu.pdf]** Liao, P.-S., Chen, T.-S., & Chung, P.-C. (2001). A fast algorithm for multilevel thresholding. *Journal of Information Science and Engineering, 17*(5), 713–727. https://doi.org/10.6688/JISE.2001.17.5.1
* **[5.MTIS-Kapur.pdf]** Yang, X., Ye, X., Zhao, D., Heidari, A. A., Xu, Z., Chen, H., & Li, Y. (2022). Multi-threshold image segmentation for melanoma based on Kapur's entropy using enhanced ant colony optimization. *Frontiers in Neuroinformatics, 16*, 1041799. https://doi.org/10.3389/fninf.2022.1041799
* **[6.MTIS-2D-local-mean.pdf]** Ben Ishak, A. (2017). A two-dimensional multilevel thresholding method for image segmentation. *Applied Soft Computing, 52*, 306–322. https://doi.org/10.1016/j.asoc.2016.10.034
* **[source_code/fuzzy_entropy_based]** Paul, S. (2026). *A Fuzzy Entropy based Multi-level Image Thresholding using Differential Evolution*. MATLAB Central File Exchange. https://www.mathworks.com/matlabcentral/fileexchange/48055-a-fuzzy-entropy-based-multi-level-image-thresholding-using-differential-evolution

### 2. Survey & Tinjauan Terbaru *Multilevel Thresholding*

* Amiriebrahimabadi, M., Rouhi, Z., & Mansouri, N. (2024). A comprehensive survey of multi-level thresholding segmentation methods for image processing. *Archives of Computational Methods in Engineering*. https://doi.org/10.1007/s11831-024-10093-8
* Houssein, E. H., Helmy, B. E., Oliva, D., Elngar, A. A., & Shaban, H. (2021). Multi-level thresholding image segmentation based on nature-inspired optimization algorithms: A comprehensive review. *Artificial Intelligence Review* / *Studies in Computational Intelligence*, Springer. https://doi.org/10.1007/s10462-021-10061-z
* Pare, S., Kumar, A., Singh, G. K., & Bajaj, V. (2019). Image segmentation using multilevel thresholding: A research review. *Iranian Journal of Science and Technology, Transactions of Electrical Engineering, 44*, 1–29. https://doi.org/10.1007/s40998-019-00251-1

### 3. 2D Fuzzy Entropy & Fuzzy *Multilevel Thresholding*

* Cheng, H. D., Chen, Y. H., & Jiang, X. H. (2000). Thresholding using two-dimensional histogram and fuzzy entropy principle. *IEEE Transactions on Image Processing, 9*(4), 732–735. https://doi.org/10.1109/83.841949
* Tao, W.-B., Tian, J.-W., & Liu, J. (2003). Image segmentation by three-level thresholding based on maximum fuzzy entropy and genetic algorithm. *Pattern Recognition Letters, 24*(16), 3069–3078. https://doi.org/10.1016/S0167-8655(03)00166-1
* Song, S., Jia, H., & Ma, J. (2019). A chaotic electromagnetic field optimization algorithm based on fuzzy entropy for multilevel thresholding color image segmentation. *Entropy, 21*(4), 398. https://doi.org/10.3390/e21040398

### 4. Histogram 2D, Non-Local Means (NLM), 2D Otsu, & 2D Entropi

* Buades, A., Coll, B., & Morel, J.-M. (2005). A non-local algorithm for image denoising. In *Proceedings of the 2005 IEEE Computer Society Conference on Computer Vision and Pattern Recognition (CVPR'05)*, Vol. 2 (pp. 60–65). IEEE. https://doi.org/10.1109/CVPR.2005.38
* Gong, J., Li, L., & Chen, W. (1998). Fast recursive algorithms for two-dimensional thresholding. *Pattern Recognition, 31*(3), 295–300. https://doi.org/10.1016/S0031-3203(97)00043-5
* Sahoo, P. K., & Arora, G. (2004). A thresholding method based on two-dimensional Rényi's entropy. *Pattern Recognition, 37*(6), 1149–1161. https://doi.org/10.1016/j.patcog.2003.10.008
* Su, H., Zhao, D., Elmannai, H., Heidari, A. A., Bourouis, S., Wu, Z., Cai, Z., Gui, W., & Chen, M. (2022). Multilevel threshold image segmentation for COVID-19 chest radiography: A framework using horizontal and vertical multiverse optimization. *Computers in Biology and Medicine, 146*, 105618. https://doi.org/10.1016/j.compbiomed.2022.105618

### 5. Fondasi Kriteria Thresholding & Algoritma Optimasi `GSA`

* Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics, 9*(1), 62–66. https://doi.org/10.1109/TSMC.1979.4310076
* Kapur, J. N., Sahoo, P. K., & Wong, A. K. C. (1985). A new method for gray-level picture thresholding using the entropy of the histogram. *Computer Vision, Graphics, and Image Processing, 29*(3), 273–285. https://doi.org/10.1016/0734-189X(85)90125-2
* Sahoo, P., Wilkins, C., & Yeager, J. (1997). Threshold selection using Rényi's entropy. *Pattern Recognition, 30*(1), 71–84. https://doi.org/10.1016/S0031-3203(96)00065-9
* Rashedi, E., Nezamabadi-pour, H., & Saryazdi, S. (2009). GSA: A gravitational search algorithm. *Information Sciences, 179*(13), 2232–2248. https://doi.org/10.1016/j.ins.2009.03.004

### 6. Dataset BSDS500 & Metrik Evaluasi

* Arbelaez, P., Maire, M., Fowlkes, C., & Malik, J. (2011). Contour detection and hierarchical image segmentation. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 33*(5), 898–916. https://doi.org/10.1109/TPAMI.2010.161
* Unnikrishnan, R., Pantofaru, C., & Hebert, M. (2007). Toward objective evaluation of image segmentation algorithms. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 29*(6), 929–944. https://doi.org/10.1109/TPAMI.2007.1046
* Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). Image quality assessment: From error visibility to structural similarity. *IEEE Transactions on Image Processing, 13*(4), 600–612. https://doi.org/10.1109/TIP.2003.819861
* Zhang, L., Zhang, L., Mou, X., & Zhang, D. (2011). FSIM: A feature similarity index for image quality assessment. *IEEE Transactions on Image Processing, 20*(8), 2378–2386. https://doi.org/10.1109/TIP.2011.2109730

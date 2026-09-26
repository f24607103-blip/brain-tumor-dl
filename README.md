# Hybrid Deep Learning Framework for Brain Tumor MRI Analysis

University project (Neural Networks and Deep Learning) comparing ANN, custom CNN,
transfer learning, and a CNN-ANN hybrid for brain tumor classification, with U-Net
segmentation and Grad-CAM explainability.

**This is a research prototype, not a clinical diagnostic tool.**

## Dataset
[Figshare Brain Tumor Dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427)
— 3,064 T1-weighted contrast-enhanced MRI images, 233 patients, three classes
(meningioma, glioma, pituitary), with tumor-border masks.

## Repository structure
```
notebooks/   All experiment notebooks, run in order (01 -> 09)
app/         Streamlit demo app (classification + Grad-CAM + segmentation)
docs/        Project proposal
```

## Notebooks
| # | Notebook | What it does |
|---|---|---|
| 01 | Data pipeline | Download, patient-level split, caching, augmentation |
| 02 | ANN baseline | Dense-network classifier |
| 03 | Custom CNN | From-scratch convolutional classifier |
| 04 | Transfer learning | ResNet50, EfficientNet-B0, MobileNetV2 |
| 05 | CNN-ANN hybrid | CNN encoder + dense classifier head |
| 06 | U-Net segmentation | From-scratch tumor segmentation |
| 07 | U-Net v2 | Pretrained ResNet34 encoder + focal Tversky loss |
| 08 | Grad-CAM | Explainability, heatmap-vs-mask evaluation |
| 09 | Robustness & efficiency | Patient-level 5-fold CV, ONNX export, scalability test |

## Running the notebooks
Each notebook is written for Google Colab and expects your data/checkpoints in
Google Drive at `brain_tumor_project/` (edit `SAVE_DIR` at the top of each notebook
if your path differs). Run `01_Data_Pipeline.ipynb` first — it downloads the data
and builds everything later notebooks depend on.

## Running the demo app
```bash
cd app
# copy your trained .pt files from Drive into an "models/" folder here first
pip install -r requirements.txt
streamlit run app.py
```

## Results summary
See `notebooks/09_Robustness_and_Efficiency.ipynb` for the full cross-validated
comparison. Headline finding: transfer-learning models (ResNet50, EfficientNet-B0)
outperform the from-scratch ANN/CNN/hybrid models, with EfficientNet-B0 matching
ResNet50's accuracy at roughly 6x fewer parameters. Grad-CAM shows the models
localize meningioma and glioma noticeably better than pituitary tumors, consistent
with pituitary tumors being smaller and more deeply located.

## Limitations
Experimental research prototype only. Not clinically validated. Trained on a single
public dataset from one imaging protocol. See the project report for full discussion.

## References
- Cheng, J., et al. Brain Tumor Dataset. Figshare.
- Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for
  Biomedical Image Segmentation.
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks
  via Gradient-Based Localization. ICCV.

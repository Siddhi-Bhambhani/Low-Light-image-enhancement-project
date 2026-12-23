# Low-Light Image Enhancement (Zero-DCE–inspired CNN)

A PyTorch deep-learning model that brightens and cleans up photos taken in low light. It learns to map dark, noisy images to their well-lit versions.

> Built as a summer project for **VLG (Vision and Language Group), IIT Roorkee**.

---

## 🎯 Problem

Photos taken at night or indoors often come out dark, grainy and colour-shifted. The goal is a lightweight model that takes a low-light image and outputs an enhanced version that is brighter, clearer and closer to a properly exposed photo.

---

## 📊 Data

- **485 paired images:** each low-light image has a matching normal-light (ground-truth) version, at 600 × 400 px in RGB
- Images loaded with OpenCV, resized to 200 × 300, and scaled to [0, 1]
- **80 / 20 train–test split**

**Augmentation**, applied identically to each low/normal pair so they stay aligned:
- Resize and random crop to 128 × 128
- Random horizontal and vertical flips, and rotation up to ±10°
- Colour jitter (brightness, contrast, saturation, hue)

---

## 🧠 Model

A compact **Zero-DCE–inspired** convolutional network. Zero-DCE (Zero-Reference Deep Curve Estimation) is a lightweight approach to low-light enhancement.

```
Input (3-channel RGB)
 → 6 × [Conv2d 3×3 (16 filters) + ReLU]
 → Conv2d 3×3 (3 filters) + tanh   → residual correction x_r
Output = Input + x_r
```

- **Residual design:** the network predicts an *improvement* that is added back to the original image, so it learns what to change rather than rebuilding the whole picture.
- **About 12K parameters**, small enough to train quickly on a Colab GPU.

---

## ⚙️ Training

| Setting | Value |
|---|---|
| Loss | **MSE + 0.1 × (1 − MS-SSIM)**, combining pixel accuracy with perceptual structure |
| Optimiser | Adam (lr = 1e-3, weight decay = 1e-4) |
| LR schedule | StepLR (×0.1 every 10 epochs) |
| Batch size | 8 |
| Epochs | 20 |
| Framework | PyTorch on a Google Colab GPU |

Training loss fell steadily from about 0.11 to about 0.037. The model reached an **average PSNR of about 16.2 dB**.

---

## 🛠️ Tech Stack

`Python` · `PyTorch` · `torchvision` · `pytorch-msssim` · `OpenCV` · `NumPy` · `Matplotlib` · Google Colab

---

## ▶️ How to Run

```bash
git clone https://github.com/Siddhi-Bhambhani/Low-Light-image-enhancement-project.git
cd Low-Light-image-enhancement-project
pip install torch torchvision pytorch-msssim opencv-python numpy matplotlib
jupyter notebook "Vlg_zero (1).ipynb"
```

Put your paired images in two folders, `high/` (normal light) and `low/` (low light), with matching filenames. Then update the folder paths in the notebook, which currently point to Google Drive.

---

## 🚀 Possible Improvements

- Use the full Zero-DCE curve-estimation formulation with its no-reference losses (exposure, colour constancy, spatial consistency)
- Report PSNR and SSIM on the held-out test split, and add before/after image comparisons
- Try deeper U-Net or Retinex-based architectures for stronger denoising

---

## 📁 Repository Structure

```
├── Vlg_zero (1).ipynb        # Final notebook: data prep, model, training, evaluation
├── model.pth                 # Saved model weights
├── VLG SUMMER PROJECT.pdf    # Project report
└── README.md
```

---

## 👩‍💻 Author

**Siddhi Bhambhani**

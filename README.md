# PPE Detection System (Safety Helmet & Vest)

Real-time computer vision application built with **YOLOv8**, **OpenCV**, and **Streamlit** to automate Personal Protective Equipment (PPE) compliance monitoring in industrial and construction environments.

**Live demo:** https://vesthelmetdeploy.streamlit.app/

## Features

- **Multi-class object detection:** detects safety helmets and vests in images and videos.
- **Interactive dashboard:** real-time confidence-threshold adjustment and analytics summary (detection counts).
- **Fine-tuned YOLOv8 model** for fast inference, with a Streamlit interface ready for local or cloud deployment.

## Tech Stack

Python · YOLOv8 (Ultralytics) · OpenCV · Streamlit · NumPy · Pillow

## Local Installation & Setup

```bash
git clone https://github.com/Mahmoud7722/Safety-Helmet-Vest-Detection-Using-YOLOv8.git
cd Safety-Helmet-Vest-Detection-Using-YOLOv8
pip install -r requirements.txt
streamlit run app.py
```

## Repository Structure

- `app.py` — Streamlit dashboard (image/video upload, threshold control, analytics)
- `helmet-vest.ipynb` — model training notebook
- `best.pt` — fine-tuned YOLOv8 weights
- `requirements.txt` — dependencies

## Author

Mahmoud Elkholy — Electronics & Communications Engineering, Tanta University
GitHub: https://github.com/Mahmoud7722

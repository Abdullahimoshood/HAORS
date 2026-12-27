# HAORS
## Human, Animal and Object Recognition System

HAORS is an AI-powered computer vision application that detects humans, animals and everyday objects in uploaded images.

## Features
- Image upload and object detection
- Bounding-box visualization
- Detection confidence scores
- Automatic Human, Animal and Object grouping
- Individual class counts
- Detection summary and details

## Supported Classes

| Group | Classes |
|---|---|
| Human | Person |
| Animal | Dog, Cat, Bird, Horse, Cattle, Elephant |
| Object | Car, Bicycle, Couch |

## Technologies
- Python
- YOLO11n
- Ultralytics
- PyTorch
- Streamlit
- Pandas

## Installation
Install dependencies:
```bash
pip install -r requirements.txt
```

## Run the Application
```bash
streamlit run app/app.py
```

## Model
The trained model is stored at `models/haors_v2_best.pt`.

## Project Status
HAORS V2 is an experimental computer vision prototype. Further dataset expansion and evaluation are needed to improve generalization and reliability.

## Project Structure
```text
HAORS/
├── app/
│   └── app.py
├── models/
│   └── haors_v2_best.pt
├── reports/
├── assets/
├── requirements.txt
└── README.md
```

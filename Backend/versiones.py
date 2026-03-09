import sys

print("===== VERSIONES DEL ENTORNO =====\n")

# Python
print(f"Python: {sys.version}\n")

# Flask
import flask
print("flask:", flask.__version__)

# Flask-CORS
import flask_cors
print("flask-cors:", flask_cors.__version__)

# PyTorch
import torch
print("torch:", torch.__version__)

# Pillow
import PIL
print("Pillow:", PIL.__version__)

# NumPy
import numpy as np
print("numpy:", np.__version__)

# Albumentations
import albumentations
print("albumentations:", albumentations.__version__)

# timm
import timm
print("timm:", timm.__version__)

# joblib
import joblib
print("joblib:", joblib.__version__)

# XGBoost
import xgboost
print("xgboost:", xgboost.__version__)

print("\n===== FIN =====")

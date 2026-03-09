from flask import Flask, request, jsonify
import torch
from PIL import Image
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import timm
import os
import joblib
from xgboost import XGBClassifier
from flask_cors import CORS

# ---------------------- Configuración ----------------------
app = Flask(__name__)
CORS(app)
class Config:
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    NUM_CLASSES = 5

CLASSES = ['Catarata', 'Conjuntivitis', 'Normal', 'Parpado', 'Uveitis']

MODEL_MAP = {
    'DeiT.pth': ('deit_tiny_patch16_224', 224),
    'DenseNet.pth': ('densenet121', 224),
    'Inception.pth': ('inception_next_small', 224),
    'ResNet.pth': ('resnet18', 224),
    'ViT.pth': ('vit_tiny_patch16_224', 224)
}

# ---------------------- Transformaciones ----------------------
def get_val_transforms(img_size):
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

def process_image(image, img_size):
    image = image.convert('RGB')
    image_np = np.array(image)
    transformed = get_val_transforms(img_size)(image=image_np)
    tensor = transformed['image'].unsqueeze(0)
    return tensor.to(Config.DEVICE)

# ---------------------- Cargar modelos una vez ----------------------
loaded_models = {}
for model_file, (model_name, img_size) in MODEL_MAP.items():
    path = os.path.join(os.getcwd(), model_file)
    model = timm.create_model(model_name, pretrained=False, num_classes=Config.NUM_CLASSES)
    model.load_state_dict(torch.load(path, map_location=Config.DEVICE))
    model.to(Config.DEVICE)
    model.eval()
    loaded_models[model_file] = (model, img_size)

# Cargar XGBoost e LabelEncoder
xgb_model = XGBClassifier()
xgb_model.load_model("modelo_xgboost.json")
le = joblib.load("label_encoder.pkl")

# ---------------------- Predicción ----------------------
def predict_models(image):
    individual_results = {}
    prob_features = []

    for model_file, (model, img_size) in loaded_models.items():
        image_tensor = process_image(image, img_size)
        with torch.no_grad():
            outputs = model(image_tensor)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
            pred_class = CLASSES[int(np.argmax(probs))]

        individual_results[model_file] = {
            'predicted_class': pred_class,
            'probabilities': {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}
        }

        prob_features.extend(probs.tolist())

    # Híbrido
    prob_features_np = np.array(prob_features).reshape(1, -1)
    pred_encoded = xgb_model.predict(prob_features_np)
    hybrid_class = le.inverse_transform(pred_encoded)[0]
    hybrid_probs = xgb_model.predict_proba(prob_features_np)[0]
    hybrid_probs_dict = {le.classes_[i]: float(hybrid_probs[i]) for i in range(len(hybrid_probs))}

    final_results = {
        'individual_models': individual_results,
        'hibrido': {
            'predicted_class': hybrid_class,
            'probabilities': hybrid_probs_dict
        }
    }

    return final_results

# ---------------------- Ruta Flask ----------------------
@app.route('/predecir', methods=['POST'])
def predecir():
    if "imagen" not in request.files:
        return jsonify({"error": "Debes enviar una imagen en el campo 'imagen'"}), 400

    archivo = request.files["imagen"]

    try:
        imagen = Image.open(archivo.stream)  # Abrir directamente desde el archivo recibido
        resultado = predict_models(imagen)
        return jsonify(resultado)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ---------------------- Ejecutar ----------------------
if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=True)



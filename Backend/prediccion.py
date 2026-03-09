import torch
from PIL import Image
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import timm
import json
import os
import joblib
from xgboost import XGBClassifier

# ---------------------- Configuración ----------------------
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

def process_image(image_path, img_size):
    image = Image.open(image_path).convert('RGB')
    image_np = np.array(image)
    transformed = get_val_transforms(img_size)(image=image_np)
    tensor = transformed['image'].unsqueeze(0)
    return tensor.to(Config.DEVICE)

def load_model(model_path, model_name, num_classes=Config.NUM_CLASSES):
    model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
    model.load_state_dict(torch.load(model_path, map_location=Config.DEVICE))
    model.to(Config.DEVICE)
    model.eval()
    return model

# ---------------------- Predicción individual ----------------------
def predict_individual(image_path):
    results = {}
    prob_features = []  # Para XGBoost

    for model_file, (model_name, img_size) in MODEL_MAP.items():
        model_path = os.path.join(os.getcwd(), model_file)
        model = load_model(model_path, model_name)
        image_tensor = process_image(image_path, img_size)

        with torch.no_grad():
            outputs = model(image_tensor)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
            pred_class = CLASSES[int(np.argmax(probs))]

        results[model_file] = {
            'predicted_class': pred_class,
            'probabilities': {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}
        }

        prob_features.extend(probs.tolist())

    return results, np.array(prob_features).reshape(1, -1)

# ---------------------- Predicción híbrida ----------------------
def predict_hybrid(prob_features):
    xgb_model = XGBClassifier()
    xgb_model.load_model("modelo_xgboost.json")
    le = joblib.load("label_encoder.pkl")

    pred_encoded = xgb_model.predict(prob_features)
    pred_class = le.inverse_transform(pred_encoded)[0]

    # Probabilidades por clase
    probs = xgb_model.predict_proba(prob_features)[0]
    prob_dict = {le.classes_[i]: float(probs[i]) for i in range(len(probs))}

    return {
        'predicted_class': pred_class,
        'probabilities': prob_dict
    }

# ---------------------- Ejemplo de uso ----------------------
if __name__ == "__main__":
    image_path = r"C:\Users\Alejandro\Software\Eyeres Rerd\Imagenes\division\test\Uveitis\676.jpg"

    individual_results, prob_features = predict_individual(image_path)
    hybrid_result = predict_hybrid(prob_features)

    final_results = {
        'individual_models': individual_results,
        'hibrido': hybrid_result
    }

    print(json.dumps(final_results, indent=4))

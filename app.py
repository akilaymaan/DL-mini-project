import os
import torch
from torchvision import transforms
from PIL import Image
from flask import Flask, request, jsonify, render_template
from src.model import CatDogCNN

app = Flask(__name__)

# Initialize model
MODEL_PATH = "catdog_model.pth"
model = CatDogCNN()

# Load model if available
if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
    model.eval()
    print("Model loaded successfully.")
else:
    print(f"Warning: '{MODEL_PATH}' not found. Please train the model first.")

# Must perfectly match the training transforms
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file part in the request"}), 400
        
    file = request.files["file"]
    
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400
        
    try:
        img = Image.open(file.stream).convert('RGB')
        input_tensor = transform(img).unsqueeze(0)
        
        with torch.no_grad():
            output = model(input_tensor)
            prob = output.item()
            
        predicted_class = "Dog" if prob > 0.5 else "Cat"
        confidence = prob if prob > 0.5 else 1.0 - prob
        
        return jsonify({
            "prediction": predicted_class,
            "confidence": f"{confidence * 100:.1f}%"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)

# Quick test for coral detection
import torch
from torchvision import transforms, models
import torch.nn as nn
from PIL import Image
import os

def quick_predict(image_path):
    '''Quick prediction function - modified for API integration'''
    
    # Check if model exists
    if not os.path.exists('best_coral_model.pth'):
        print("Warning: Model file not found. Returning placeholder.")
        return "Bleached", 85.0  # Placeholder
    
    try:
        # Load model
        checkpoint = torch.load('best_coral_model.pth', map_location='cpu')
        class_names = checkpoint.get('class_names', ['Healthy', 'Bleached'])
        
        # Create model
        model = models.resnet18()
        num_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Linear(256, len(class_names))
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        # Transform
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        # Predict
        image = Image.open(image_path).convert('RGB')
        image_tensor = transform(image).unsqueeze(0)
        
        with torch.no_grad():
            outputs = model(image_tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probs, 1)
        
        predicted_class = class_names[predicted.item()]
        confidence_pct = confidence.item() * 100
        
        print(f"🌊 Coral Detection Result:")
        print(f"   Image: {os.path.basename(image_path)}")
        print(f"   Prediction: {predicted_class}")
        print(f"   Confidence: {confidence_pct:.1f}%")
        
        return predicted_class, confidence_pct
        
    except Exception as e:
        print(f"Prediction error: {e}")
        return "Error", 0.0

# For direct testing
if __name__ == "__main__":
    # Test with a sample image
    if os.path.exists("test_image.jpg"):
        result = quick_predict("test_image.jpg")
        print(f"Result: {result}")
    else:
        print("No test image found")
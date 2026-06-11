import torch
import torch.nn as nn
import timm
from torchvision import transforms, models
from PIL import Image

# -----------------------------
# CLASS NAMES
# -----------------------------
class_names = [
    'Bacterial_spot',
    'Early_blight',
    'Late_blight',
    'Leaf_Mold',
    'Septoria_leaf_spot',
    'Spider_mites',
    'Target_Spot',
    'Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato_mosaic_virus',
    'Healthy'
]

class TomatoHybridModel(nn.Module):

    def __init__(self, num_classes):

        super(TomatoHybridModel, self).__init__()

        # ConvNeXt Tiny Backbone
        self.backbone = timm.create_model(
            'convnext_tiny',
            pretrained=True,
            num_classes=0,
            global_pool=''
        )

        self.feature_dim = 768

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.feature_dim,
            nhead=8,
            dim_feedforward=1024,
            dropout=0.1,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=1
        )

        # Classification Layer
        self.classifier = nn.Linear(
            self.feature_dim,
            num_classes
        )

    def forward(self, x):

        # Extract CNN Features
        features = self.backbone(x)

        # Flatten Spatial Dimensions
        features = features.flatten(2)

        # Convert for Transformer
        features = features.permute(0, 2, 1)

        # Transformer Encoder
        transformer_out = self.transformer(features)

        # Global Average Pooling
        pooled_out = transformer_out.mean(dim=1)

        # Final Classification
        return self.classifier(pooled_out)


# Instantiate your custom hybrid architecture
model = TomatoHybridModel(num_classes=10)

# Load the trained weights from your models folder
state_dict = torch.load("models/tomato_disease_model.pth", map_location=torch.device('cpu'))

# Inject the weights into your architecture structure
model.load_state_dict(state_dict)

# Set the model to evaluation mode
model.eval()

# -----------------------------
# IMAGE TRANSFORM
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -----------------------------
# LOAD IMAGE
# -----------------------------
image_path = "test.JPG"   # Put your test image name here

image = Image.open(image_path).convert("RGB")
image = transform(image)
image = image.unsqueeze(0)

# -----------------------------
# PREDICTION
# -----------------------------
with torch.no_grad():
    outputs = model(image)
    _, predicted = torch.max(outputs, 1)

predicted_class = class_names[predicted.item()]

print(f"\nPredicted Disease: {predicted_class}")
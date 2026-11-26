import streamlit as st
import torch
import torch.nn as nn
from streamlit_drawable_canvas import st_canvas
import numpy as np
from PIL import Image

# Select CPU or GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define the same neural network architecture
class DigitClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.network(x)

# Create the model
model = DigitClassifier().to(device)

# Load trained weights
model.load_state_dict(
    torch.load(
        "models/digit_classifier.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

def preprocess_image(image_data):
    # Convert canvas image to grayscale
    image = Image.fromarray(
        image_data.astype("uint8")
    ).convert("L")

    # Crop the digit
    bbox = image.getbbox()

    if bbox is None:
        return None

    image = image.crop(bbox)

    # Resize while preserving proportions
    image.thumbnail((20, 20), Image.Resampling.LANCZOS)

    # Place digit on a 28x28 black background
    new_image = Image.new("L", (28, 28), 0)

    x = (28 - image.width) // 2
    y = (28 - image.height) // 2

    new_image.paste(image, (x, y))

    # Calculate the centre of mass
    pixels = np.array(new_image, dtype=np.float32)
    total = pixels.sum()

    if total == 0:
        return None

    rows, cols = np.indices(pixels.shape)

    center_x = (cols * pixels).sum() / total
    center_y = (rows * pixels).sum() / total

    # Shift the digit's centre of mass to the image centre
    shift_x = 13.5 - center_x
    shift_y = 13.5 - center_y

    new_image = new_image.transform(
        (28, 28),
        Image.Transform.AFFINE,
        (1, 0, -shift_x, 0, 1, -shift_y),
        resample=Image.Resampling.BICUBIC
    )

    # Convert to normalized PyTorch tensor
    image_tensor = torch.tensor(
        np.array(new_image),
        dtype=torch.float32
    ) / 255.0

    return image_tensor.unsqueeze(0).unsqueeze(0).to(device)


st.title("Handwritten Digit Classifier")
st.write("Draw a digit from 0 to 9 below, and the model will recognize it.")

canvas_result = st_canvas(
    fill_color="#000000",
    stroke_width=22,
    stroke_color="#FFFFFF",
    background_color="#000000",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
    return_image_data=True,
)   

if st.button("Predict"):
    if canvas_result.image_data is not None:
        image_data = canvas_result.image_data

        # Check whether the canvas contains a drawing
        if np.max(image_data[:, :, :3]) == 0:
            st.warning("Please draw a digit first!")
        else:
            # Preprocess the drawing
            image_tensor = preprocess_image(image_data)

            if image_tensor is None:
                st.warning("Please draw a digit first!")
            else:
                # Ask the model to make a prediction
                with torch.no_grad():
                    output = model(image_tensor)
                    probabilities = torch.softmax(output, dim=1)

                    confidence, prediction = torch.max(probabilities, dim=1)

                prediction = prediction.item()
                confidence = confidence.item() * 100

                st.success(f"Predicted Digit: {prediction}")
                st.write(f"Confidence: {confidence:.2f}%")

# Images Identification, Object Detection
import base64
import json
import ollama
from ultralytics import YOLO
import cv2

# Define path
image_path = "/Images/x.jpeg"
output_path = "/Users/macadmin/Desktop/annotated_output.jpg"

# Step 1: Encode image for Ollama
def encode_image(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

image_b64 = encode_image(image_path)

# Step 2: Ask Ollama which parts are visible
ollama_response = ollama.chat(
    model="llama3.2-vision",
    messages=[
        {
            "role": "user",
            "content": """
You are the global leader of `FIELD NAME`.

Identify parts visible across the image from the following list:
[`ITEMS LIST`]

List only the parts those are visible in the image. Return the list in JSON array format.
""",
            "images": [image_b64]
        }
    ],
    format="json"
)

# Extract list of detected parts
try:
    visible_parts = json.loads(ollama_response['message']['content'])
    print("Ollama detected:", visible_parts)
except Exception as e:
    print("Failed to parse Ollama response:", e)
    visible_parts = []

# Step 3: Run YOLOv8 Detection
model = YOLO("yolov8m.pt")  # You can use 'yolov8n.pt' for smaller models
results = model(image_path)[0]

# Step 4: Map YOLO class names to match parts
# Ensure YOLO's label names align with our predefined list (case insensitive match)
yolo_labels = results.names

# Step 5: Annotate only matched parts
image = cv2.imread(image_path)

for box in results.boxes:
    class_id = int(box.cls)
    label = yolo_labels[class_id].lower()

    # Check if this YOLO label matches anything in Ollama's output
    if any(label in vp.lower() for vp in visible_parts):
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, yolo_labels[class_id], (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

# Step 6: Save Annotated Image
cv2.imwrite(output_path, image)
print(f"Annotated image saved to: {output_path}")

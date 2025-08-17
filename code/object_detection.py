from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont
import json
from dotenv import load_dotenv
import os

load_dotenv()

client = genai.Client(api_key=os.getenv("API_KEY"))

# Modified prompt to request specific animal names
prompt = "Detect all of the prominent animals in the image. For each animal, provide its specific name (e.g., 'lion', 'elephant', 'zebra'). The box_2d should be [ymin, xmin, ymax, xmax] normalized to 0-1000 and include the label."

image_path = "code/animals.jpg"
image = Image.open(image_path)

config = types.GenerateContentConfig(
  response_mime_type="application/json"
  )

response = client.models.generate_content(model="gemini-2.5-flash",
                                          contents=[image, prompt],
                                          config=config
                                          )

width, height = image.size
bounding_boxes = json.loads(response.text)

# Create a drawing context
draw = ImageDraw.Draw(image)

# Define a font for the labels
try:
    font = ImageFont.truetype("arial.ttf", 20)
except IOError:
    font = ImageFont.load_default()

# Iterate through the detected objects and draw bounding boxes
for bounding_box in bounding_boxes:
    if "box_2d" in bounding_box and "label" in bounding_box:
        box = bounding_box["box_2d"]
        label = bounding_box["label"]  # This will now contain the animal name

        # Convert normalized coordinates to absolute pixel coordinates
        abs_y1 = int(box[0] / 1000 * height)
        abs_x1 = int(box[1] / 1000 * width)
        abs_y2 = int(box[2] / 1000 * height)
        abs_x2 = int(box[3] / 1000 * width)

        # Draw the rectangle
        draw.rectangle([abs_x1, abs_y1, abs_x2, abs_y2], outline="red", width=3)

        # Draw the label text
        draw.text((abs_x1, abs_y1 - 25), label, fill="red", font=font)

# Save the new image with bounding boxes
output_image_path = "code/animals_with_boxes.jpg"
image.save(output_image_path)

print(f"Image with bounding boxes saved to {output_image_path}")
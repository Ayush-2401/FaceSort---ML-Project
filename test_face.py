import sys
import os
import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.vector_engine import VectorIndex
from app.image_processor import apply_clahe, get_embedding

def main():
    # interactive mode if no args
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        # Prompt the user
        print("--- FaceSort Tester ---")
        image_path = input("Enter the path to the image file: ").strip()
        # Handle drag-and-drop quotes
        if image_path.startswith('"') and image_path.endswith('"'):
            image_path = image_path[1:-1]

    if not image_path:
        print("No path provided. Exiting.")
        return
    if not os.path.exists(image_path):
        print(f"Error: File not found at {image_path}")
        return

    # Load Vector Index
    index_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'database', 'vector_index.pkl')
    vector_index = VectorIndex(index_path=index_path)
    
    if len(vector_index.flat_vectors) == 0:
        print("Warning: The database is empty. Please train on some faces first using the web interface.")
        return

    print(f"Loading image: {image_path}")
    # Load Image (BGR for OpenCV)
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print("Error: Failed to load image. Is it a valid image file?")
        return

    # Initialize Detector (MTCNN) just for this test script
    # We use this to find the face since we don't have manual ROI here
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    mtcnn = MTCNN(keep_all=True, device=device)

    # Convert to RGB for MTCNN
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    print("Detecting faces...")
    # Detect
    boxes, _ = mtcnn.detect(img_rgb)

    if boxes is None:
        print("Result: NOT DETECTED (No face found by automatic detector)")
        return

    print(f"Found {len(boxes)} face(s). Processing...")

    for i, box in enumerate(boxes):
        # Coordinates
        x1, y1, x2, y2 = [int(b) for b in box]
        
        # Clamp to image bounds
        h, w, _ = img_bgr.shape
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)
        
        # Crop (Consistency: Use BGR crop exactly like the app)
        face_crop = img_bgr[y1:y2, x1:x2]
        
        if face_crop.size == 0:
            continue

        # Pipeline: Balance -> Embed -> Search
        balanced = apply_clahe(face_crop)
        vector = get_embedding(balanced)
        
        if vector is not None:
            name, dist = vector_index.find_match(vector, tolerance=0.6) # Using strict tolerance
            
            # Additional confidence check
            # Distance 0.0 - 0.6 is usually a match. 
            # > 0.6 is likely unknown but 'find_match' returns None if > tolerance.
            
            if name:
                print(f"Face {i+1}: DETECTED -> {name} (Confidence Distance: {dist:.4f})")
            else:
                print(f"Face {i+1}: UNKNOWN (Not in database, Distance: {dist:.4f})")
        else:
            print(f"Face {i+1}: Error generating embedding.")

if __name__ == "__main__":
    main()

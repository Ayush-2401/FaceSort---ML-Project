import cv2
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1

# Initialize FaceNet model
# pretrained='vggface2' is a common starting point
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

def apply_clahe(image_bgr):
    """
    Applies CLAHE to the L-channel of a BGR image.
    Step B in architecture: Adaptive Image Balancing.
    """
    try:
        # Convert to LAB color space
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        
        # Split channels
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L-channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        cl = clahe.apply(l)
        
        # Merge channels
        limg = cv2.merge((cl, a, b))
        
        # Convert back to BGR
        final = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        return final
    except Exception as e:
        print(f"Error in CLAHE: {e}")
        return image_bgr # Fallback to original

def get_embedding(face_crop_bgr):
    """
    Generates a 128-d (or 512-d depending on model config) vector for the face.
    Step C in architecture: Feature Extraction.
    """
    try:
        # Preprocessing for FaceNet
        # 1. Resize to 160x160 (standard for InceptionResnetV1)
        img = cv2.resize(face_crop_bgr, (160, 160))
        
        # 2. Convert to RGB (OpenCV is BGR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 3. Normalize and convert to Tensor
        # Standard InceptionResnetV1 input is float [0,1] or whitened. 
        # facenet-pytorch expects [0, 255] byte tensor if we use their 'fixed_image_standardization' 
        # or we just divide by 255. Let's convert to float tensor [0,1] then normalize if needed.
        # Actually facenet_pytorch handles normalization if we use their MTCNN but we are doing manual crops.
        # We will manually normalize to [-1, 1] which is what fixed_image_standardization does aproximately
        
        img = np.transpose(img, (2, 0, 1)) # CxHxW
        img = torch.tensor(img).float().to(device)
        
        # Fixed image standardization: (x - 127.5) / 128.0
        img = (img - 127.5) / 128.0
        
        # Add batch dimension
        img = img.unsqueeze(0)
        
        # Generate embedding
        with torch.no_grad():
            embedding = resnet(img)
            
        # Return as numpy array (128-d)
        return embedding.cpu().detach().numpy().flatten()
        
    except Exception as e:
        print(f"Error in embedding: {e}")
        return None

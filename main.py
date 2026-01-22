import cv2
import torch
import numpy as np

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model_type = "MiDaS_small" 
midas = torch.hub.load("intel-isl/MiDaS", model_type)
midas.to(device).eval()

midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = midas_transforms.small_transform

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    # Convert to RGB for the model
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    input_batch = transform(img_rgb).to(device)

    with torch.no_grad():
        prediction = midas(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=frame.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()
        
        depth_map = prediction.cpu().numpy()
        threshold = depth_map.max() * 0.8
        mask = (depth_map > threshold).astype(np.uint8) * 255

        # Create 3-channel masks
        mask_3d = cv2.merge([mask, mask, mask]) # For the human
        mask_inv_3d = cv2.bitwise_not(mask_3d) # For the background

        # Blur and Combine
        background_img = cv2.imread("background.jpg")
        background = np.array(background_img, np.uint8)
        background = cv2.resize(background_img, mask_3d.shape[:2][::-1])
        
        foreground = cv2.bitwise_and(frame, mask_3d)
        background = cv2.bitwise_and(background, mask_inv_3d)
        
        combined = cv2.add(foreground, background)
        cv2.imshow("Virtual background", combined)

    if cv2.waitKey(1) & 0xFF == 27: break

cap.release()
cv2.destroyAllWindows()
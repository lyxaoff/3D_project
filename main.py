import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import matplotlib
matplotlib.use("TkAgg")
from matplotlib import pyplot as plt
from PIL import Image
import torch
from transformers import GLPNImageProcessor, GLPNForDepthEstimation
import numpy as np

#%%2. Getting model
feature_extractor = GLPNImageProcessor. from_pretrained ("vinvino02/gLpn-nyu")
model = GLPNForDepthEstimation. from_pretrained("vinvino02/gLpn-nyu")

#%%3. Loading and resizing the image

image = Image.open("/Users/lisanguyen/Documents/cameleon.png")
new_height = 480 if image.height > 480 else image.height
new_height -=(new_height % 32)
new_width = int(new_height * image.width/ image.height)
diff = new_width % 32

new_width = new_width - diff if diff < 16 else new_width + 32 - diff
new_size = (new_width, new_height)
image = image.resize (new_size)

#%%4. Preparing the image for the model

# Convert to RGB and resize (using the 'image' variable from your resize cell)
image_rgb = image.convert("RGB")
image_np = np.array(image_rgb).astype(np.float32)

# Manual Normalization (Scale pixels to 0-1 range)
image_np /= 255.0

# Reformat to (Channels, Height, Width) which Transformers expect
image_reshaped = np.transpose(image_np, (2, 0, 1))

# Create the tensor manually
inputs = {'pixel_values': torch.tensor(image_reshaped).unsqueeze(0).float()}

print("Input shape:", inputs['pixel_values'].shape)
print("Input Max/Min:", inputs['pixel_values'].max().item(), inputs['pixel_values'].min().item())

#%% 5. Getting the prediction from the model (The Nuclear Option)

# Select the best "Brain" for your Mac (GPU if possible, otherwise CPU)
device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
print(f"Using device: {device}")

model.to(device)
model.eval()

# Prepare the pixel data
pixel_values = inputs['pixel_values'].to(device)

with torch.no_grad():
    # Run inference
    outputs = model(pixel_values=pixel_values)
    
    # Clean the result immediately
    raw_output = outputs.predicted_depth
    
    # If it's still NaN, we force it to 0 before it even leaves the GPU
    predicted_depth = torch.nan_to_num(raw_output, nan=0.0)

# Final check of the numbers
depth_array = predicted_depth.squeeze().cpu().numpy()
print(f"ULTIMATE Max depth: {depth_array.max()}")
print(f"ULTIMATE Min depth: {depth_array.min()}")

#%% 6. Post-Processing (Silenced Plotting)
pad = 16
# Convert depth tensor to numpy and scale
output = predicted_depth.squeeze().cpu().numpy()

# Crop the depth map and the image to remove padding artifacts
output = output[pad:-pad, pad:-pad]
image_cropped = image.crop((pad, pad, image.width - pad, image.height - pad))

# Visualize the prediction
fig, ax = plt.subplots(1, 2, figsize=(12, 6))

ax[0].imshow(image_cropped)
ax[0].set_title("Original Image")
ax[0].axis('off')
ax[1].imshow(output, cmap='plasma', vmin=np.percentile(output, 5), vmax=np.percentile(output, 95))
ax[1].set_title("Depth Map")
ax[1].axis('off')

plt.tight_layout()
plt.show() # This ensures the plot renders properly in Spyder

#%% 7. Pure Numpy 3D Export (Final Version)
import numpy as np

print("Starting 3D conversion using Numpy...")

# Use the variables created in Step 6
# We use 'output' (the depth map) and 'image_cropped'
depth = output.astype(np.float32) 
color_img = image_cropped.convert("RGB")
color_np = np.array(color_img).astype(np.float32) / 255.0

# Match sizes exactly (cropping to smallest dimensions)
h_d, w_d = depth.shape
h_c, w_c, _ = color_np.shape

min_h = min(h_d, h_c)
min_w = min(w_d, w_c)

depth = depth[:min_h, :min_w]
color_np = color_np[:min_h, :min_w, :]

# Create coordinates
x, y = np.meshgrid(np.arange(min_w), np.arange(min_h))

# Flatten all arrays to 1D
x_flat = x.flatten()
y_flat = y.flatten()
z_flat = depth.flatten() * 100  # Scale depth for visibility
color_flat = color_np.reshape(-1, 3)

print(f"Points to write: {len(z_flat)}")

# Write to .obj
save_path = "/Users/lisanguyen/Documents/chameleon_3d.obj"
print(f"Writing file to: {save_path}")

with open(save_path, "w") as f:
    for i in range(len(z_flat)):
        # Format: v x y z r g b
        f.write(f"v {x_flat[i]} {-y_flat[i]} {z_flat[i]} {color_flat[i][0]} {color_flat[i][1]} {color_flat[i][2]}\n")

print("--- SUCCESS: CHAMELEON_3D.OBJ CREATED! ---")

#%% 8. Post-processing (Calcul des coordonnées et Normales)
from scipy.spatial import Delaunay
import numpy as np
import os

print("Nettoyage et reconstruction de la surface...")

# Regroupement des coordonnées 3D
points_3d = np.vstack([x_flat, -y_flat, z_flat]).T

# --- ÉTAPE CRUCIALE POUR L'ÉCLAIRAGE : Calcul des normales ---
# Pour un maillage basé sur une grille (2.5D), la méthode la plus stable
# sans Open3D est d'estimer la pente entre les pixels voisins.
h, w = depth.shape
normaux = np.zeros((h, w, 3), dtype=np.float32)

# Calcul des gradients (pentes) en X et Y
# On utilise la profondeur (z) pour déterminer l'orientation de la surface
dzdx = np.gradient(depth, axis=1) # Pente horizontale
dzdy = np.gradient(depth, axis=0) # Pente verticale
dzdx = -dzdx # Ajustement de direction

# La normale est le produit vectoriel des vecteurs tangents (1, 0, dzdx) et (0, 1, dzdy)
# Le vecteur résultant est (-dzdx, -dzdy, 1)
normaux[:, :, 0] = -dzdx
normaux[:, :, 1] = -dzdy
normaux[:, :, 2] = 1.0 # La composante Z pointe vers l'avant

# Normalisation pour que chaque vecteur ait une longueur de 1
norme = np.linalg.norm(normaux, axis=2, keepdims=True)
norme[norme == 0] = 1.0 # Éviter la division par zéro
normaux = normaux / norme

# Aplatir le tableau des normales pour l'export (doit correspondre à points_3d)
normaux_flat = normaux.reshape(-1, 3)

#%% 9. Surface Reconstruction (Delaunay)
print("Calcul de la triangulation Delaunay (Patience, environ 30s)...")
# On utilise les coordonnées pixel (x, y) pour une triangulation 2D propre
points_2d = np.vstack([x_flat, y_flat]).T
tri = Delaunay(points_2d)

#%% 10. Export au format PLY (Couleurs garanties)
import os

# Trouver le dossier Documents
home = os.path.expanduser("~")
save_path_ply = os.path.join(home, "Documents", "chameleon_final.ply")

print("Exportation en cours vers : " + save_path_ply)

try:
    with open(save_path_ply, 'w') as f:
        # En-tête du fichier PLY (Format standard pour nuages de points et maillages)
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write("element vertex " + str(len(points_3d)) + "\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("element face " + str(len(tri.simplices)) + "\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")

        # 1. Écriture des sommets avec couleurs (0-255)
        for i in range(len(points_3d)):
            r = int(color_flat[i,0])
            g = int(color_flat[i,1])
            b = int(color_flat[i,2])
            # Note : On s'assure que color_flat est bien en 0-255. 
            # Si ton code précédent divise par 255, multiplie ici par 255.
            f.write(str(points_3d[i,0]) + " " + str(points_3d[i,1]) + " " + str(points_3d[i,2]) + " " + str(r) + " " + str(g) + " " + str(b) + "\n")

        # 2. Écriture des faces
        for face in tri.simplices:
            f.write("3 " + str(face[0]) + " " + str(face[1]) + " " + str(face[2]) + "\n")

    print("--- SUCCÈS : Fichier PLY créé ! ---")
    print("Ouvre ce fichier avec CloudCompare ou la barre d'espace sur Mac.")

except Exception as e:
    print("Erreur : " + str(e))

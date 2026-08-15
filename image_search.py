import os
import cv2
import numpy as np
from tkinter import Tk, filedialog, Button, Label, Frame
from PIL import Image, ImageTk
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from scipy.spatial.distance import cosine

class ImageSearchApp:
    def __init__(self, dataset_dir, top_n=5):
        self.dataset_dir = dataset_dir
        self.top_n = top_n
        self.root = Tk()
        self.root.title("Image Search Clothes App")
        
        # Initialize ResNet50 with avg pooling
        self.resnet_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
        self.dataset_features = []
        self.dataset_images = []

        # Load dataset features
        self._load_dataset()

        # Build GUI
        self._build_gui()

    def _extract_features(self, image_path):
        """Extract ResNet50 features with multi-crop for robustness"""
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Multi-crop: center resize + horizontal flip
        crops = [cv2.resize(image, (224, 224)), cv2.flip(cv2.resize(image, (224, 224)), 1)]
        
        features_list = []
        for crop in crops:
            x = np.expand_dims(crop, axis=0)
            x = preprocess_input(x)
            feat = self.resnet_model.predict(x, verbose=0).flatten()
            features_list.append(feat)
        
        # Average and normalize
        features = np.mean(features_list, axis=0)
        features = features / np.linalg.norm(features)
        
        return features

    def _load_dataset(self):
        """Recursively load all images from dataset and extract features"""
        feats = []
        paths = []
        for root_dir, dirs, files in os.walk(self.dataset_dir):
            for file in files:
                if file.lower().endswith((".jpg", ".jpeg", ".png")):
                    path = os.path.join(root_dir, file)
                    try:
                        feat = self._extract_features(path)
                        feats.append(feat)
                        paths.append(path)
                    except Exception as e:
                        print(f"Skipping {file}: {e}")
        self.dataset_images = paths
        self.dataset_features = np.array(feats)
        print(f"✅ Loaded {len(self.dataset_images)} images from dataset.")

    def _search_similar(self, query_path):
        """Find top N similar images using cosine similarity"""
        if self.dataset_features is None or len(self.dataset_features) == 0:
            print("⚠️ Dataset not loaded properly or empty.")
            return []

        query_feat = self._extract_features(query_path)
        similarities = [1 - cosine(query_feat, feat) for feat in self.dataset_features]
        idxs = np.argsort(similarities)[::-1][:self.top_n]  # descending order
        return [self.dataset_images[i] for i in idxs]

    def _upload_and_search(self):
        """Upload an image and search dataset"""
        file_path = filedialog.askopenfilename(
            filetypes=[("Image Files", ("*.jpg", "*.jpeg", "*.png"))]
        )

        if file_path:
            # Display uploaded (query) image
            img = Image.open(file_path).resize((150, 150))
            img_tk = ImageTk.PhotoImage(img)
            self.query_panel.config(image=img_tk)
            self.query_panel.image = img_tk

            # Search similar
            results = self._search_similar(file_path)
            for i, res in enumerate(results):
                im = Image.open(res).resize((120, 120))
                imtk = ImageTk.PhotoImage(im)
                self.result_panels[i].config(image=imtk)
                self.result_panels[i].image = imtk

    def _build_gui(self):
        """Build Tkinter GUI"""
        btn = Button(self.root, text="Upload Image", command=self._upload_and_search)
        btn.pack(pady=10)

        # Panel for uploaded image
        self.query_panel = Label(self.root)
        self.query_panel.pack(pady=10)

        # Frame for result images
        res_frame = Frame(self.root)
        res_frame.pack()
        self.result_panels = []
        for _ in range(self.top_n):
            lbl = Label(res_frame)
            lbl.pack(side="left", padx=5)
            self.result_panels.append(lbl)

    def run(self):
        """Run Tkinter main loop"""
        self.root.mainloop()

# Example usage:
# dataset_dir = "path_to_your_dataset"
# app = ImageSearchApp(dataset_dir)
# app.run()

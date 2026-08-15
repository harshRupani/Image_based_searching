import os
from image_search import ImageSearchApp

if __name__ == "__main__":
    # dataset directory should contain your clothes images
    dataset_dir = os.path.join(os.path.dirname(__file__), "dataset2")
    app = ImageSearchApp(dataset_dir=dataset_dir)
    app.run()

import os
import cv2
import numpy as np
import random
from concurrent.futures import ThreadPoolExecutor, as_completed

def load_image(file_path, new_width, new_height, label_idx):
    try:
        image = cv2.imread(file_path, cv2.IMREAD_COLOR)
        if image is not None:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_resized = cv2.resize(image, (new_width, new_height))
            return image_resized, label_idx
    except Exception:
        pass
    return None, None

def load_ImageRGB_dataset(dataset, path, max_workers=8):
    new_height = 128
    new_width = 128

    dataset_path = os.path.join(path, dataset)
    # Get only directories
    labels = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]
    labels.sort() # Sort to ensure consistent class mapping between train and test
  
    # Create a dictionary mapping directory names to integers
    label_mapping = {label_name: idx for idx, label_name in enumerate(labels)}
    print(f"[{dataset.upper()}] Found {len(labels)} classes: {label_mapping}")

    X = []
    y = []
    
    tasks = []
    # Use ThreadPoolExecutor to load images in parallel
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for label in labels:
            label_dir = os.path.join(dataset_path, label)
            label_idx = label_mapping[label]
            for file in os.listdir(label_dir):
                file_path = os.path.join(label_dir, file)
                if os.path.isfile(file_path):
                    tasks.append(executor.submit(load_image, file_path, new_width, new_height, label_idx))
        
        # Collect results as they complete
        for future in as_completed(tasks):
            img, lbl = future.result()
            if img is not None:
                X.append(img)
                y.append(lbl)

    return np.array(X), np.array(y).astype('uint8')

def get_class_names(path, dataset='train'):
    labels = [d for d in os.listdir(os.path.join(path, dataset)) if os.path.isdir(os.path.join(path, dataset, d))]
    labels.sort()
    return labels

def create_data_ImageRGB(path):
    # load both sets separately:
    X, y = load_ImageRGB_dataset('train', path)
    X_test, y_test = load_ImageRGB_dataset('test', path)
    return X, y, X_test, y_test

# Process raw data before training
class DatasetPreprocessor:
    @staticmethod
    def process_image(src_path, dest_path, target_size):
        try:
            img = cv2.imread(src_path)
            if img is not None:
                # Standardize image size (original image is already cropped)
                img_resized = cv2.resize(img, target_size)
                cv2.imwrite(dest_path, img_resized)
        except Exception:
            pass # Skip if there are junk/corrupted files

    @staticmethod
    def process_and_split(source_dir, dest_dir, target_size=(128, 128), split_ratio=0.7, max_workers=8):
        """
        Read images from source_dir, resize to target_size,
        and split into train/test sets based on split_ratio, saving to dest_dir.
        Optimized with multi-threading.
        """
        train_dir = os.path.join(dest_dir, 'train')
        test_dir = os.path.join(dest_dir, 'test')
        
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(test_dir, exist_ok=True)
            
        # Get the list of classes (subdirectories like Dog, Cat)
        classes = [d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))]
        
        tasks = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for cls in classes:
                cls_source_dir = os.path.join(source_dir, cls)
                cls_train_dir = os.path.join(train_dir, cls)
                cls_test_dir = os.path.join(test_dir, cls)
                
                os.makedirs(cls_train_dir, exist_ok=True)
                os.makedirs(cls_test_dir, exist_ok=True)
                
                files = [f for f in os.listdir(cls_source_dir) if os.path.isfile(os.path.join(cls_source_dir, f))]
                random.shuffle(files) # Randomly shuffle the file list
                
                split_index = int(len(files) * split_ratio)
                train_files = files[:split_index]
                test_files = files[split_index:]
                
                print(f"Queuing class '{cls}': {len(train_files)} train images, {len(test_files)} test images...")
                
                # Submit tasks to thread pool
                for f in train_files:
                    tasks.append(executor.submit(DatasetPreprocessor.process_image, os.path.join(cls_source_dir, f), os.path.join(cls_train_dir, f), target_size))
                for f in test_files:
                    tasks.append(executor.submit(DatasetPreprocessor.process_image, os.path.join(cls_source_dir, f), os.path.join(cls_test_dir, f), target_size))
            
            # Wait for all processing to complete
            for _ in as_completed(tasks):
                pass

        print("Processing, resizing, and splitting data completed (Multi-threaded)!")

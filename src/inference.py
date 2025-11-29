from ultralytics import YOLO
from pathlib import Path
import torch
from PIL import Image
import numpy
from src.config import load_config


class YOLOv11Inference:
    def __init__(self, model_name):
        self.model = YOLO(model=model_name, task="detect")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        config = load_config()
        
        self.conf_threshold = config["model"]["conf_threshold"]
        self.extensions = config["data"]["image_extensions"]
    
    def process_image(self, image_path):
        # process single image and return it
        results = self.model.predict(source=image_path,
                                    conf=self.conf_threshold,
                                    device=self.device)
        
        detection = []
        class_counts = {}

        for result in results:
            for box in result.boxes:
                cls = result.names[int(box.cls)]
                conf = float(box.conf)
                bbox = box.xyxy[0].tolist()
                
                detection.append({
                    "class" : cls,
                    "confidence" : conf,
                    "bbox" : bbox,
                    "count" : 1
                })
                
                class_counts[cls] = class_counts.get(cls, 0) + 1
                
        for det in detection:
            det['count'] = class_counts[det['class']]
            
        return {
            "image_path" : str(image_path),
            "detections" : detection,
            "total_ojects" : len(detection),
            "unique_class" : list(class_counts.keys()),
            "class_counts" : class_counts
        }
        
        

    def process_directory(self, directory):
        metadata = []
        
        patterens = [f"*{ext}" for ext in self.extensions]
        image_paths = []
        for pattern in patterens:
            image_paths.extend((Path(directory).glob(pattern)))
            
        for img_path in image_paths:
            try:
                # metadata = self.process_image(img_path)
                
                metadata.append(self.process_image(img_path))
            except Exception as e:
                print(f'Error processing {img_path}: {str(e)}')
                continue
        
        return metadata
#!/bin/bash

# Download YOLO model files
echo "Downloading YOLO model files..."

wget https://pjreddie.com/media/files/yolov3.weights
wget https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg
wget https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names

echo "Done! Now run:"
echo "python webcam_detection.py"

#!/bin/bash

echo "Downloading MobileNet SSD model..."

wget https://github.com/chuanqi305/MobileNet-SSD/raw/master/mobilenet_iter_73000.caffemodel
wget https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt

echo "Done! Now run:"
echo "python webcam_detection_v2.py"

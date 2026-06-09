from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('runs/detect/train/weights/best.pt')

    model.predict(
        source='dataset/test/images',
        save=True,
        conf=0.5
    )
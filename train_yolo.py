from ultralytics import YOLO

# ใช้โมเดล YOLO ที่เล็กสุด (หรือใช้ yolov8s.pt, yolov8m.pt ตามต้องการ)
model = YOLO("yolov8n.pt")

# เทรนโมเดล
model.train(
    data="dataset/data.yaml",         # ✅ ถูกต้อง — กำหนด dataset
    epochs=50,                       # ✅ เทรนได้นานหน่อย เหมาะกับ dataset เล็ก
    patience=10,                      # ✅ มี early stopping ถ้า val ไม่ดีขึ้นใน 10 รอบ (ดีมาก)
    batch=8,                          # ✅ ปลอดภัยกับ CPU แต่ถ้า batch=4 ไหว จะเทรนไวขึ้น
    imgsz=(640),                      # ✅ ใช้ขนาด 640x640 (เป็น square) — ดีสำหรับ YOLO
    project="runs/train",            # ✅ ถูกต้อง — ที่เก็บผลลัพธ์
    name="digits-segment-model-1.0", # ✅ ชื่อโมเดล ชัดเจนและมีเวอร์ชัน
    augment=True                      # ✅ เปิดการเพิ่มข้อมูล — ช่วยให้เรียนรู้หลากหลายขึ้น
)

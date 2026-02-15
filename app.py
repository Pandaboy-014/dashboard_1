from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO
import cv2
import numpy as np
import base64
from PIL import Image
import io

app = Flask(__name__)

# โหลดโมเดล
try:
    model = YOLO('best.pt')
    print("✅ Model loaded successfully")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

def get_image_base64(image_array):
    """แปลง Numpy Array เป็น Base64 (รองรับ RGB)"""
    img = Image.fromarray(image_array)
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG")
    img_str = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return img_str

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    
    file = request.files['file']
    conf_threshold = float(request.form.get('conf', 0.15))
    gsd_val = float(request.form.get('gsd', 0.05))

    # อ่านรูปภาพ
    img_bytes = file.read()
    img = Image.open(io.BytesIO(img_bytes))
    img_array = np.array(img)

    # รัน AI
    results = model(img_array, conf=conf_threshold)
    
    # เตรียมภาพสำหรับวาด
    plot_img = img_array.copy()
    
    # ==========================================
    # 📐 คำนวณขนาดตัวหนังสือ (Adaptive - Small Size)
    # ==========================================
    img_h, img_w = plot_img.shape[:2]
    
    # *** ปรับตัวหารเป็น 1000 เพื่อให้ตัวหนังสือเล็ก ***
    font_scale = min(img_w, img_h) / 1000.0 
    
    # ปรับขั้นต่ำให้เล็กลงอีก (0.4 คือเล็กมาก)
    font_scale = max(font_scale, 0.4) 
    
    # เส้นบางลงให้เข้ากับขนาด
    thickness = max(1, int(font_scale * 1.5)) 
    # ==========================================
    
    boxes = results[0].boxes
    num_cracks = len(boxes)
    max_len_cm = 0.0
    crack_data = []
    
    found_high = False
    found_medium = False
    names = model.names
    font = cv2.FONT_HERSHEY_SIMPLEX

    if num_cracks > 0:
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            w = box.xywh[0, 2].item() * gsd_val
            h = box.xywh[0, 3].item() * gsd_val
            length_cm = (w**2 + h**2)**0.5
            if length_cm > max_len_cm:
                max_len_cm = length_cm

            cls_id = int(box.cls[0])
            class_name = names[cls_id] 
            conf = box.conf.item()
            crack_id = f"C-{i+1:02d}"

            # Logic กำหนดสี
            severity = "Low"
            color = (0, 255, 0)
            
            if class_name == 'vertical':
                severity = "High"
                found_high = True
                color = (255, 0, 0)
            elif class_name == 'diagonal':
                severity = "Medium"
                found_medium = True
                color = (255, 165, 0)
            elif class_name == 'hairline':
                if length_cm > 50: 
                    severity = "Medium"
                    found_medium = True
                    color = (255, 165, 0)
                else:
                    severity = "Low"
                    color = (20, 182, 20)

            # วาดกล่อง (เส้นบางลงนิดนึงให้ดูไม่รก)
            cv2.rectangle(plot_img, (x1, y1), (x2, y2), color, thickness)
            
            # Label
            label = f"{crack_id} {class_name} {conf*100:.1f}%"
            
            # คำนวณขนาดพื้นหลัง
            (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
            
            # วาดพื้นหลังทึบ
            cv2.rectangle(plot_img, (x1, y1 - text_h - 10), (x1 + text_w, y1), color, -1)
            
            # เขียนตัวหนังสือ
            cv2.putText(plot_img, label, (x1, y1 - 5), font, font_scale, (255, 255, 255), thickness)

            crack_data.append({
                "id": crack_id,
                "type": class_name,
                "conf": f"{conf*100:.1f}%",
                "length": f"{length_cm:.2f}",
                "severity": severity,
                "loc": f"[{x1}, {y1}]"
            })

    processed_image_b64 = get_image_base64(plot_img)
    original_image_b64 = get_image_base64(img_array)

    status = "Safe (ปกติ)"
    risk_level = "Low"
    if found_high:
        status = "Critical (อันตราย - พบรอยแนวดิ่ง)"
        risk_level = "High"
    elif found_medium:
        status = "Warning (เฝ้าระวัง - พบรอยเฉียง/ยาว)"
        risk_level = "Medium"
    elif num_cracks > 0:
        status = "Safe (ไม่อันตราย - รอยแตกลายงา)"
        risk_level = "Low"

    return jsonify({
        'original_image': original_image_b64,
        'processed_image': processed_image_b64,
        'num_cracks': num_cracks,
        'max_len': f"{max_len_cm:.2f}",
        'status': status,
        'risk_level': risk_level,
        'crack_data': crack_data
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
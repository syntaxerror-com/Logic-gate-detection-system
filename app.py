import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from PIL import Image
import os
from datetime import datetime

# Set page config
st.set_page_config(
    page_title="Semiconductor Gate Detector",
    page_icon="🔌",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 5px;
        padding: 15px;
        margin: 10px 0;
    }
    .info-box {
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        border-radius: 5px;
        padding: 15px;
        margin: 10px 0;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------
# HybridGateDetector
# -------------------------------
class HybridGateDetector:
    def __init__(self, verification_model_path=None):
        self.verification_model = self.build_verification_model()
        self.training_data_dir = "adaptive_training_data"
        # Keep a narrow window if you want, though fallback logic below will route patches well
        self.uncertainty_threshold_low = 0.45
        self.uncertainty_threshold_high = 0.55

        self.initialize_training_directories()

        if verification_model_path and os.path.exists(verification_model_path):
            self.verification_model.load_weights(verification_model_path)
            st.success("Pre-trained model loaded successfully!")

    def build_verification_model(self):
        """CNN model to verify if detected regions are actually gates"""
        model = keras.Sequential([
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3)),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(1, activation='sigmoid')
        ])

        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        return model

    def initialize_training_directories(self):
        """Initialize directories for adaptive training data"""
        directories = [
            f"{self.training_data_dir}/gates",
            f"{self.training_data_dir}/non_gates",
            f"{self.training_data_dir}/uncertain"
        ]
        for directory in directories:
            os.makedirs(directory, exist_ok=True)

    def save_training_example(self, image_patch, label, template_name="unknown", position=(0, 0), confidence=0.0, score=0.0):
        """
        Save patch into adaptive_training_data/{gates,non_gates,uncertain}
        Filename encodes gate type, position, ML confidence, template score, timestamp.
        """
        try:
            out_dir = os.path.join(self.training_data_dir, label)
            os.makedirs(out_dir, exist_ok=True)

            x, y = position
            ts = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            filename = f"{template_name}_{x}x{y}_conf{confidence:.3f}_score{score:.3f}_{ts}.jpg"
            out_path = os.path.join(out_dir, filename)

            if image_patch is not None and image_patch.size > 0:
                ok = cv2.imwrite(out_path, image_patch)
                if not ok:
                    st.warning(f"Could not write file to {out_path}. Check write permissions.")
            else:
                st.warning("Skipped saving: empty patch.")
        except Exception as e:
            st.error(f"Failed to save training example: {e}")

    def verify_detection(self, image_patch, template_name="unknown", position=(0, 0)):
        """Use ML to verify if template matching result is actually a gate"""
        try:
            if image_patch.size == 0:
                return False, 0.0
            patch_resized = cv2.resize(image_patch, (64, 64))
            patch_normalized = patch_resized / 255.0
            patch_expanded = np.expand_dims(patch_normalized, axis=0)

            prediction = self.verification_model.predict(patch_expanded, verbose=0)
            confidence = float(prediction[0][0])
            is_gate = confidence > 0.5
            return is_gate, confidence
        except Exception as e:
            st.error(f"Verification error: {e}")
            return False, 0.0

# -------------------------------
# Template Matching + NMS with scores
# -------------------------------
def nms_rects(rects, overlapThresh=0.3):
    """
    rects: list of [x1, y1, x2, y2, score]
    Returns a filtered list of rects after Non-Maximum Suppression (by score).
    """
    if len(rects) == 0:
        return []

    boxes = np.array(rects, dtype=float)
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    scores = boxes[:, 4]

    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]  # sort by score desc

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter)

        inds = np.where(iou <= overlapThresh)[0]
        order = order[inds + 1]

    return boxes[keep].tolist()

def match_template_with_nms(large_image, template, threshold=0.8, nms_overlap=0.3):
    """
    Template matching that returns detections with template scores and applies score-aware NMS.
    Returns: list of dicts {point:(x,y), size:(w,h), score:float}
    """
    large_gray = cv2.cvtColor(large_image, cv2.COLOR_BGR2GRAY)
    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    w, h = template_gray.shape[::-1]

    res = cv2.matchTemplate(large_gray, template_gray, cv2.TM_CCOEFF_NORMED)
    ys, xs = np.where(res >= threshold)

    rects = []
    for x, y in zip(xs, ys):
        score = float(res[y, x])
        rects.append([x, y, x + w, y + h, score])

    # NMS (keep highest-score overlapping)
    kept = nms_rects(rects, overlapThresh=nms_overlap)

    detections = []
    for x1, y1, x2, y2, score in kept:
        detections.append({
            "point": (int(x1), int(y1)),
            "size": (int(x2 - x1), int(y2 - y1)),
            "score": float(score)
        })
    return detections, w, h

# -------------------------------
# Drawing
# -------------------------------
def draw_results(image, detections, template_name, color):
    result_image = image.copy()
    for i, detection in enumerate(detections):
        pt = detection['point']
        w, h = detection['size']
        confidence = detection.get('confidence', 0.0)
        is_verified = detection.get('verified', False)

        if is_verified:
            box_color = color
            thickness = 3
            status = "✓ VERIFIED"
        else:
            box_color = (128, 128, 128)
            thickness = 1
            status = "✗ REJECTED"

        cv2.rectangle(result_image, pt, (pt[0] + w, pt[1] + h), box_color, thickness)
        # Show both ML conf and template score if available
        label = f"{template_name}-{i+1} {status} (ML {confidence:.2f} / TM {detection.get('score',0):.2f})"

        (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.rectangle(result_image, (pt[0], pt[1] - text_height - 5), (pt[0] + text_width, pt[1] - 2), box_color, -1)
        cv2.putText(result_image, label, (pt[0], pt[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    return result_image

# -------------------------------
# App
# -------------------------------
def main():
    # Header
    st.markdown('<h1 class="main-header">🔌 Semiconductor Gate Detection System</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("📁 Upload Circuit Image")
        uploaded_file = st.file_uploader(
            "Choose a circuit image", 
            type=['jpg', 'jpeg', 'png'],
            help="Upload a clear image of your semiconductor circuit diagram"
        )
        
        st.header("⚙️ Detection Settings")
        confidence_threshold = st.slider(
            "Template Match Threshold", 
            min_value=0.1, 
            max_value=1.0, 
            value=0.8, 
            step=0.05,
            help="Minimum normalized template-match score to consider a hit"
        )
        enable_ml_verification = st.checkbox(
            "Enable ML Verification", 
            value=True,
            help="Use machine learning to verify detections"
        )
        save_adaptive_patches = st.checkbox(
            "Save patches for adaptive training",
            value=True,
            help="Saves verified/rejected/uncertain patches into adaptive_training_data/"
        )
        st.caption("Routing rule: ML strong → gates/non_gates; ML gray zone → fallback to template score.")

        st.header("📊 Template Status")
        template_files = {
            'AND Gate': 'and.jpg',
            'OR Gate': 'or.jpg', 
            'NOT Gate': 'not.jpg',
            'NOR Gate': 'nor.jpg'
        }
        for gate_name, filename in template_files.items():
            if os.path.exists(filename):
                st.success(f"✅ {gate_name}")
            else:
                st.error(f"❌ {gate_name}")
        
        st.header("ℹ️ Instructions")
        st.info("""
        1. Upload a circuit diagram image
        2. Adjust thresholds if needed
        3. Click 'Detect Gates' to analyze
        4. View results and cost analysis
        """)

    # Main content area
    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📸 Original Circuit")
            image = Image.open(uploaded_file)
            st.image(image, use_column_width=True)
            large_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            st.success(f"Image loaded successfully! Size: {large_image.shape}")

        if st.button("🔍 Detect Gates", type="primary", use_container_width=True):
            with st.spinner("🔄 Processing circuit image..."):
                # Check templates
                required_templates = ['and.jpg', 'or.jpg', 'not.jpg', 'nor.jpg']
                missing = [t for t in required_templates if not os.path.exists(t)]
                if missing:
                    st.error(f"❌ Missing template files: {', '.join(missing)}")
                    st.info("Please ensure all template images are in the same directory as this app.")
                    return

                template_configs = [
                    {'file': 'and.jpg', 'name': 'AND', 'threshold': confidence_threshold, 'color': (0, 255, 0)},
                    {'file': 'or.jpg',  'name': 'OR',  'threshold': confidence_threshold, 'color': (255, 0, 0)},
                    {'file': 'not.jpg', 'name': 'NOT', 'threshold': confidence_threshold, 'color': (0, 0, 255)},
                    {'file': 'nor.jpg', 'name': 'NOR', 'threshold': confidence_threshold, 'color': (255, 255, 0)}
                ]
                loaded_templates = []
                for cfg in template_configs:
                    img = cv2.imread(cfg['file'])
                    if img is not None:
                        loaded_templates.append({'image': img, **cfg})

                detector = HybridGateDetector()

                result_image = large_image.copy()
                all_detections = []

                progress_bar = st.progress(0)
                status_text = st.empty()

                for idx, cfg in enumerate(loaded_templates):
                    status_text.text(f"Processing {cfg['name']} gates...")
                    detections, w, h = match_template_with_nms(
                        large_image, cfg['image'], threshold=cfg['threshold'], nms_overlap=0.3
                    )

                    verified_detections = []
                    for det in detections:
                        (x, y) = det['point']
                        (pw, ph) = det['size']
                        score = det['score']
                        patch = large_image[y:y+ph, x:x+pw]

                        if patch.shape[0] >= 10 and patch.shape[1] >= 10:
                            # Default values if ML is disabled
                            is_gate = score >= cfg['threshold']
                            confidence = 1.0 if is_gate else 0.0

                            if enable_ml_verification:
                                is_gate_ml, confidence_ml = detector.verify_detection(patch, cfg['name'], (x, y))
                                # Decision: strong ML signals route directly
                                if confidence_ml >= 0.70:
                                    final_label = "gates"
                                    is_gate = True
                                    confidence = confidence_ml
                                elif confidence_ml <= 0.30:
                                    final_label = "non_gates"
                                    is_gate = False
                                    confidence = confidence_ml
                                else:
                                    # ML is gray-zone → fallback to template score
                                    if score >= cfg['threshold']:
                                        final_label = "gates"
                                        is_gate = True
                                        confidence = confidence_ml
                                    elif score <= (cfg['threshold'] - 0.10):
                                        final_label = "non_gates"
                                        is_gate = False
                                        confidence = confidence_ml
                                    else:
                                        final_label = "uncertain"
                                        is_gate = is_gate_ml  # keep ML verdict for drawing
                                        confidence = confidence_ml
                            else:
                                # No ML → decide purely by template score
                                final_label = "gates" if is_gate else "non_gates"

                            # Save patch if enabled
                            if save_adaptive_patches:
                                detector.save_training_example(
                                    image_patch=patch,
                                    label=final_label,
                                    template_name=cfg['name'],
                                    position=(x, y),
                                    confidence=confidence,
                                    score=score
                                )

                            detection_info = {
                                'point': (x, y),
                                'size': (pw, ph),
                                'confidence': confidence,
                                'verified': (final_label == "gates"),
                                'template': cfg['name'],
                                'score': score,
                                'label': final_label
                            }
                            verified_detections.append(detection_info)

                    result_image = draw_results(result_image, verified_detections, cfg['name'], cfg['color'])
                    all_detections.extend(verified_detections)
                    progress_bar.progress((idx + 1) / len(loaded_templates))

                status_text.text("✅ Processing complete!")

                with col2:
                    st.subheader("🎯 Detection Results")
                    result_rgb = cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)
                    st.image(result_rgb, use_column_width=True)
                
                # Summary
                st.subheader("📊 Detection Summary")
                total_detected = len(all_detections)
                total_verified = sum(1 for d in all_detections if d['label'] == "gates")
                total_rejected = sum(1 for d in all_detections if d['label'] == "non_gates")
                total_uncertain = sum(1 for d in all_detections if d['label'] == "uncertain")

                col3, col4, col5, col5b = st.columns(4)
                with col3:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("Total Detections", total_detected)
                    st.markdown('</div>', unsafe_allow_html=True)
                with col4:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("✅ Routed to gates/", total_verified)
                    st.markdown('</div>', unsafe_allow_html=True)
                with col5:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("🚫 Routed to non_gates/", total_rejected)
                    st.markdown('</div>', unsafe_allow_html=True)
                with col5b:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("🤔 Routed to uncertain/", total_uncertain)
                    st.markdown('</div>', unsafe_allow_html=True)

                # Gate type breakdown
                st.subheader("🔧 Gate Type Breakdown")
                gate_data = []
                for cfg in loaded_templates:
                    t_dets = [d for d in all_detections if d['template'] == cfg['name']]
                    gate_data.append({
                        'Gate Type': cfg['name'],
                        'Total Detected': len(t_dets),
                        'To gates/': sum(1 for d in t_dets if d['label'] == "gates"),
                        'To non_gates/': sum(1 for d in t_dets if d['label'] == "non_gates"),
                        'To uncertain/': sum(1 for d in t_dets if d['label'] == "uncertain")
                    })
                for gate in gate_data:
                    col6, col7, col8, col9 = st.columns(4)
                    with col6:
                        st.write(f"**{gate['Gate Type']}**")
                    with col7:
                        st.write(f"gates/: {gate['To gates/']}")
                    with col8:
                        st.write(f"non_gates/: {gate['To non_gates/']}")
                    with col9:
                        st.write(f"uncertain/: {gate['To uncertain/']}")

                # Cost calculation (counts all detections per type)
                st.subheader("💰 Circuit Cost Analysis")
                gate_costs = {'NOT': 1, 'AND': 2, 'OR': 2, 'NOR': 3}
                total_cost = 0
                cost_data = []
                for cfg in loaded_templates:
                    name = cfg['name']
                    detections = [d for d in all_detections if d['template'] == name]
                    count = len(detections)
                    cost_per_gate = gate_costs.get(name, 0)
                    cost_for_type = count * cost_per_gate
                    total_cost += cost_for_type
                    cost_data.append({
                        'Gate Type': name,
                        'Count': count,
                        'Cost per Gate': cost_per_gate,
                        'Total Cost': cost_for_type
                    })
                for item in cost_data:
                    col10, col11, col12, col13 = st.columns(4)
                    with col10:
                        st.write(f"**{item['Gate Type']}**")
                    with col11:
                        st.write(f"Count: {item['Count']}")
                    with col12:
                        st.write(f"Unit Cost: {item['Cost per Gate']}")
                    with col13:
                        st.write(f"**{item['Total Cost']} units**")

                st.markdown("---")
                col14, col15 = st.columns([1, 2])
                with col14:
                    st.subheader("Total Circuit Cost")
                with col15:
                    st.subheader(f"**{total_cost} units**")

                # Save result image
                cv2.imwrite('gate_detection_result.jpg', result_image)
                st.success("💾 Result saved as 'gate_detection_result.jpg'")

    else:
        st.markdown("""
        <div class="info-box">
        <h3>👋 Welcome to the Semiconductor Gate Detection System!</h3>
        <p>This tool uses advanced computer vision and machine learning to detect and analyze logic gates in circuit diagrams.</p>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("🚀 How to Use")
            st.info("""
            1. **Upload** a circuit image using the sidebar
            2. **Adjust** detection settings if needed
            3. **Click** the 'Detect Gates' button
            4. **View** results and cost analysis
            """)
        with col2:
            st.subheader("🔧 Supported Gates")
            st.success("""
            - **AND Gates** 🟢
            - **OR Gates** 🔵  
            - **NOT Gates** 🔴
            - **NOR Gates** 🟡
            """)
        st.subheader("📋 Requirements")
        st.warning("""
        Before starting, ensure you have the following template images in the same directory:
        - `and.jpg` - AND gate template
        - `or.jpg` - OR gate template
        - `not.jpg` - NOT gate template  
        - `nor.jpg` - NOR gate template
        """)

if __name__ == "__main__":
    main()

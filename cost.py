import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from PIL import Image
import os

# Your existing HybridGateDetector class and functions here
# (Copy all the class definitions and functions from your original code)

def main():
    print("🔌 SEMICONDUCTOR GATE DETECTION SYSTEM")
    print("=" * 50)
    
    # Ask for image path
    image_path = input("Enter the path to your circuit image: ").strip().strip('"')
    
    if not os.path.exists(image_path):
        print("❌ File not found!")
        return
    
    # Load image
    large_image = cv2.imread(image_path)
    if large_image is None:
        print("❌ Could not load image!")
        return
    
    print(f"✅ Image loaded - Size: {large_image.shape}")
    
    # Check for templates
    required_templates = ['and.jpg', 'or.jpg', 'not.jpg', 'nor.jpg']
    missing_templates = []
    
    for template_file in required_templates:
        if not os.path.exists(template_file):
            missing_templates.append(template_file)
    
    if missing_templates:
        print(f"❌ Missing template files: {', '.join(missing_templates)}")
        return
    
    # Load templates
    template_configs = [
        {'file': 'and.jpg', 'name': 'AND', 'threshold': 0.8},
        {'file': 'or.jpg', 'name': 'OR', 'threshold': 0.8},
        {'file': 'not.jpg', 'name': 'NOT', 'threshold': 0.8},
        {'file': 'nor.jpg', 'name': 'NOR', 'threshold': 0.8}
    ]
    
    loaded_templates = []
    template_colors = {
        'AND': (0, 255, 0), 'OR': (255, 0, 0), 
        'NOT': (0, 0, 255), 'NOR': (255, 255, 0)
    }
    
    for config in template_configs:
        template_img = cv2.imread(config['file'])
        if template_img is not None:
            loaded_templates.append({
                'image': template_img,
                'name': config['name'],
                'threshold': config['threshold'],
                'color': template_colors[config['name']]
            })
            print(f"✅ {config['name']} template loaded")
    
    # Initialize detector
    detector = HybridGateDetector()
    detector.initialize_training_directories()
    
    # Process detection
    result_image = large_image.copy()
    all_detections = []
    
    print("\n🔧 Processing gates...")
    for template_config in loaded_templates:
        points, w, h = match_template_with_nms(large_image, template_config['image'], template_config['threshold'])
        verified_detections = []
        
        for i, pt in enumerate(points):
            x, y = pt
            patch = large_image[y:y+h, x:x+w]
            
            if patch.shape[0] >= 10 and patch.shape[1] >= 10:
                is_gate, confidence = detector.verify_detection(patch, template_config['name'], (x, y))
                
                detection_info = {
                    'point': pt,
                    'size': (w, h),
                    'confidence': confidence,
                    'verified': is_gate,
                    'template': template_config['name']
                }
                verified_detections.append(detection_info)
        
        result_image = draw_results(result_image, verified_detections, template_config['name'], template_config['color'])
        all_detections.extend(verified_detections)
        
        verified_count = sum(1 for d in verified_detections if d['verified'])
        print(f"   {template_config['name']}: {len(points)} detected, {verified_count} verified")
    
    # Save and show results
    cv2.imwrite('gate_detection_result.jpg', result_image)
    
    # Display results summary
    print("\n📊 DETECTION SUMMARY")
    print("=" * 30)
    
    total_detected = len(all_detections)
    total_verified = sum(1 for d in all_detections if d['verified'])
    
    print(f"Total Detections: {total_detected}")
    print(f"✅ Verified Gates: {total_verified}")
    print(f"✗ Rejected: {total_detected - total_verified}")
    
    # Cost calculation
    print("\n💰 CIRCUIT COST ANALYSIS")
    print("=" * 28)
    
    gate_costs = {'NOT': 1, 'AND': 2, 'OR': 2, 'NOR': 3}
    total_cost = 0
    
    gate_counts = {}
    for detection in all_detections:
        gate_type = detection['template']
        gate_counts[gate_type] = gate_counts.get(gate_type, 0) + 1
    
    for gate_type, count in gate_counts.items():
        cost_per_gate = gate_costs.get(gate_type, 0)
        cost_for_type = count * cost_per_gate
        total_cost += cost_for_type
        print(f"  {gate_type}: {count} × {cost_per_gate} = {cost_for_type} units")
    
    print(f"  {'Total Cost:':<10} {total_cost} units")
    print(f"\n💾 Result saved as 'gate_detection_result.jpg'")

if __name__ == "__main__":
    main()
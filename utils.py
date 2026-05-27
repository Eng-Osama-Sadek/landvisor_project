import numpy as np

def simulate_point_labels(full_mask, num_points_per_class=5):
    """
    تحويل القناع الكامل إلى نقاط عشوائية
    """
    h, w = full_mask.shape
    point_mask = np.zeros_like(full_mask)
    
    unique_classes = np.unique(full_mask)
    
    for cls in unique_classes:
        # البحث عن أماكن تواجد الفئة
        coords = np.argwhere(full_mask == cls)
        if len(coords) > 0:
            # اختيار عدد محدد من النقاط عشوائياً
            num_points = min(num_points_per_class, len(coords))
            indices = np.random.choice(len(coords), num_points, replace=False)
            
            for idx in indices:
                r, c = coords[idx]
                point_mask[r, c] = 1 # وضع علامة في هذا المكان
                
    return point_mask
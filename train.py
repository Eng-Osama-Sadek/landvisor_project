import torch
from loss_functions import PartialCrossEntropyLoss
from utils import simulate_point_labels

# إعداد الـ Loss Function
criterion = PartialCrossEntropyLoss()

# مثال افتراضي (تخيل أن هذه هي البيانات القادمة من الموديل)
# batch_size=1, classes=2, H=10, W=10
pred = torch.randn(1, 2, 10, 10, requires_grad=True) 
target = torch.zeros(1, 10, 10, dtype=torch.long)
# محاكاة قناع نقاط
point_mask = torch.zeros(1, 10, 10)
point_mask[0, 2, 2] = 1  # نقطة معلومة
point_mask[0, 5, 5] = 1  # نقطة معلومة

# حساب الـ Loss
loss = criterion(pred, target, point_mask)

print(f"Calculated Partial CE Loss: {loss.item()}")

# هنا ستضيف خطوات التدريب (optimizer.zero_grad(), loss.backward(), optimizer.step())
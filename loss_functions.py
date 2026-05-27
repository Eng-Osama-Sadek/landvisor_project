import torch
import torch.nn as nn
import torch.nn.functional as F

class PartialCrossEntropyLoss(nn.Module):
    def __init__(self):
        super(PartialCrossEntropyLoss, self).__init__()

    def forward(self, pred, target, point_mask):
        """
        pred: التوقعات من النموذج (Batch, Classes, H, W)
        target: التوسيم الحقيقي (Batch, H, W)
        point_mask: القناع الذي يحتوي على 1 للنقاط المعلومة و0 للبقية
        """
        # حساب Loss لكل بكسل بدون جمع
        loss = F.cross_entropy(pred, target, reduction='none')
        
        # تطبيق القناع (نضرب في القناع لنأخذ فقط قيم النقاط)
        masked_loss = loss * point_mask
        
        # قسمة مجموع الخسارة على عدد النقاط (مع إضافة قيمة صغيرة جداً لتجنب القسمة على صفر)
        return masked_loss.sum() / (point_mask.sum() + 1e-6)
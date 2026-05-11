import numpy as np

class Evaluator :
    
    def __init__(self) :
        pass

    def evaluate_mask(self, gt_mask : np.ndarray, pred_mask : np.ndarray) -> dict :
        # 1. 입력 데이터 정규화
        gt = (gt_mask > 0).astype(np.uint8)
        pred = (pred_mask > 0).astype(np.uint8)

        # 교집합, 합집합 계산
        intersection = np.logical_and(gt, pred).sum()
        union = np.logical_or(gt, pred).sum()

        # 2. IoU 계산
        iou = intersection / (union + 1e-6)     # 1e-6 : 분모가 0이 되는 것 방지

        # 3. Dice Score 계산
        dice = (2.0 * intersection) / (gt.sum() + pred.sum() + 1e-6)

        return {
            "iou" : round(float(iou), 4),
            "dice_score" : round(float(dice), 4)}
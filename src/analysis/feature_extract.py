import cv2
import numpy as np

class LesionFeatureExtractor :
    
    def __init__(self) :
        pass

    def extract_features(self, binary_mask: np.ndarray, confidence_score: float) -> dict :
        # 마스크 데이터 타입, 값 0 ~ 255로 정규화
        mask = binary_mask.astype(np.uint8)
        if np.max(mask) == 1 :
            mask = mask * 255

        # 1. 면적 계산
        # 픽셀 값이 255(환부)인 픽셀의 총 개수
        area = np.sum(mask == 255)

        # 환부를 찾지 못하면 예외
        if area == 0 :
            return {
                "area_pixels" : 0,
                "perimeter_pixels" : 0,
                "border_irregularity" : 0.0,
                "confidence_score" : confidence_score,
                "is_uncertain": True,
                "status" : "No lesion detected"}

        # 2. 윤곽선, 둘레 추출
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 가장 큰 윤곽선을 실제 병변 취급
        largest_contour = max(contours, key = cv2.contourArea)
        perimeter = cv2.arcLength(largest_contour, True)

        is_uncertain = confidence_score < 0.85

        # 3. 경계 불규칙성 (Border Irregularity / Compactness)
        # 완벽한 원 = 1, 경계가 복잡할수록 큰 수치
        if area > 0 :
            irregularity_index = (perimeter ** 2) / (4 * np.pi * area)
        else :
            irregularity_index = 0.0

        return {
            "area_pixels" : int(area),
            "perimeter_pixels" : round(float(perimeter), 2),
            "border_irregularity" : round(float(irregularity_index), 2),
            "confidence_score" : round(confidence_score, 4),
            "is_uncertain" : is_uncertain,
            "status" : "Success"}
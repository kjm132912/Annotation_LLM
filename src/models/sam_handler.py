import torch
import numpy as np
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from src import config

class SAMHandler :
    
    def __init__(self, config_path, checkpoint_path) :
        # 1. 디바이스 설정
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"SAM 모델 초기화 : {self.device}")

        # 2. SAM 모델 로드
        self.model = build_sam2(config_path, checkpoint_path, device = self.device)
        self.predictor = SAM2ImagePredictor(self.model)

    def generate_mask(self, image_np, point_coords = None, point_labels = None, box = None) :
        # 1. 이미지 세팅 - SAM 내부적으로 이미지 특징 추출
        self.predictor.set_image(image_np)

        # 2. 프롬프트 기반 마스크 추론
        if point_coords is None and box is None :
            h, w = image_np.shape[ : 2]
            point_coords = np.array([[w // 2, h // 2]])
            point_labels = np.array([1])

        # SAM 추론 실행
        masks, scores, logits = self.predictor.predict(
            point_coords = point_coords,
            point_labels = point_labels,
            box = box,
            multimask_output = False)

        # 마스크 변환, (1, H, W) -> (H, W) 형태의 정수(0, 1)로
        final_mask = masks[0].astype(np.uint8)
        confidence_score = scores[0].item()

        if final_mask.max() == 1:
            final_mask = final_mask * 255

        return final_mask, confidence_score
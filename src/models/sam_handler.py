import torch
import numpy as np
from segment_anything import sam_model_registry, SamPredictor
from src import config

class SAMHandler :
    
    def __init__(self) :
        # 1. 디바이스 설정
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"SAM 모델 초기화 : {self.device}")

        # 2. SAM 모델 로드
        try :
            self.sam = sam_model_registry[config.SAM_MODEL_TYPE](checkpoint = config.SAM_CHECKPOINT)
            self.sam.to(device = self.device)
        except Exception as e :
            raise RuntimeError(f"SAM 가중치 로드 실패, 파일 경로를 확인하세요 : {config.SAM_CHECKPOINT}\n에러 : {e}")

        # 3. Predictor 초기화
        self.predictor = SamPredictor(self.sam)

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

        return final_mask
import os
from dotenv import load_dotenv

load_dotenv(dotenv_path="API.env")

# 1. 데이터, 결과물 경로 설정
BASE_DIR = "D:/Project/Annotation_LLM"
DATA_DIR = "D:/Project/Annotation_LLM/data"

RAW_IMAGE_DIR = "D:/Project\Annotation_LLM/data/ISIC2018_Test_Input"        # 원본 이미지 경로
MASK_DIR = "D:/Project/Annotation_LLM/data/ISIC2018_Test_GroundTruth"       # 마스크 이미지 경로
REPORT_DIR = "D:/Project/Annotation_LLM/reports"        # 최종 결과물, 리포트 저장 경로
CHECKPOINT_DIR = "D:/Project/Annotation_LLM/checkpoints"    # 모델 가중치 저장 경로

# 2. 이미지 및 데이터 파라미터
# 이미지 처리를 위한 해상도 설정
IMAGE_SIZE = 256  
BATCH_SIZE = 16
SAM_IMAGE_SIZE = 1024 

# 3. 비전 모델 설정
# SAM 가중치 파일 경로, SAM 모델 타입 설정 (vit_b, vit_l, vit_h 중 택1)
SAM_MODEL_TYPE = "vit_h" 
SAM_CHECKPOINT = "D:/Project/Annotation_LLM/checkpoints/sam_vit_h_4b8939.pth"

MEDSAM2_CHECKPOINT = "D:/Project/Annotation_LLM/checkpoints/sam2.1_hiera_large.pt"
MEDSAM2_CONFIG = "D:/Project/Annotation_LLM/segment-anything-2/sam2/configs/sam2.1/sam2.1_hiera_l.yaml"

# 4. LLM 설정
# LLM 모델명, API 키 
LLM_MODEL_NAME = "gemini-2.5-flash" 

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if GOOGLE_API_KEY is None:
    print("API.env 파일에서 GOOGLE_API_KEY를 찾을 수 없습니다. 경로를 확인하세요.")
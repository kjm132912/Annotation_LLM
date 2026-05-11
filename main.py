import os
import cv2
import numpy as np
import torch

from src import config
from src.data.dataloader import get_dataloader
from src.models.sam_handler import SAMHandler
from src.analysis.feature_extract import LesionFeatureExtractor
from src.analysis.evaluate import Evaluator
from src.visualize import Visualizer
from src.llm.report_generator import ReportGenerator

def run_pipeline() :
    print("피부 병변 분석 시작")

    # 1. 초기화 - 각 모듈 로드
    print("\n[1/6] 모듈 초기화")
    sam = SAMHandler()
    extractor = LesionFeatureExtractor()
    evaluator = Evaluator()
    visualizer = Visualizer(output_dir = config.REPORT_DIR)
    llm_generator = ReportGenerator()

    # 2. 데이터 로드
    print(f"\n[2/6] 데이터 로드 (경로 : {config.RAW_IMAGE_DIR})")
    dataloader = get_dataloader(config.RAW_IMAGE_DIR, config.MASK_DIR, is_train = False)
    
    # 첫 번째 배치에서 하나의 이미지(7번째)만 가져와서 테스트
    images, gt_masks = next(iter(dataloader))
    image_tensor = images[6]
    gt_mask_tensor = gt_masks[6]

    # PyTorch(C, H, W) -> Numpy(H, W, C), 값 복원(0~255)
    image_np = (image_tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    gt_mask_np = gt_mask_tensor.squeeze().numpy() # (1, H, W) -> (H, W)
    gt_mask_np = (gt_mask_np * 255).astype(np.uint8)

    # 3. SAM 모델 추론, 마스크 생성
    print("\n[3/6] 병변 영역 분할 중")
    pred_mask = sam.generate_mask(image_np)

    # 4. 특징 추출, 성능 평가
    print("\n[4/6] 마스크에서 특징 추출 및 성능 평가")
    features = extractor.extract_features(pred_mask)
    scores = evaluator.evaluate_mask(gt_mask = gt_mask_np, pred_mask = pred_mask)
    
    print(f" - 추출 특징 : {features}")
    print(f" - 모델 성능 : IoU = {scores['iou']}, Dice = {scores['dice_score']}")

    # 5. 결과 시각화
    print("\n[5/6] 분석 결과 시각화 저장")
    vis_filename = "sample_result_01.png"
    visualizer.plot_comparison(
        image = image_np, 
        gt_mask = gt_mask_np, 
        pred_mask = pred_mask, 
        filename = vis_filename,
        title = f"SAM Segmentation (IoU : {scores['iou']})")

    # 6. LLM 리포트 생성
    print("\n[6/6] 리포트 작성중")
    report_filename = "sample_report_01.md"
    report_text = llm_generator.generate(features = features, save_filename = report_filename)

    print("\n 모든 단계 완료")
    print(f" - 시각화 이미지 : {os.path.join(config.REPORT_DIR, vis_filename)}")
    print(f" - 진단 리포트 : {os.path.join(config.REPORT_DIR, report_filename)}")

if __name__ == "__main__" :
    # 실행 전 폴더가 존재하는지 확인
    if not os.path.exists(config.RAW_IMAGE_DIR) or not os.path.exists(config.MASK_DIR) :
        print("데이터 폴더를 찾을 수 없습니다. config.py의 경로와 실제 폴더를 확인하세요.")
    else:
        run_pipeline()
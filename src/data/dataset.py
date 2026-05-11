import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

class ISICDataset(Dataset) :
    
    def __init__(self, image_dir, mask_dir, transform = None) :
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        
        # 디렉토리 내의 모든 이미지 파일 목록
        self.image_filenames = [f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png'))]

    def __len__(self) :
        # 전체 데이터 개수를 반환
        return len(self.image_filenames)

    def __getitem__(self, idx) :
        # 1. 원본 이미지 파일명 로드
        img_name = self.image_filenames[idx]
        img_path = os.path.join(self.image_dir, img_name)
        
        # 2. 마스크 파일명 추론 및 로드
        base_name = os.path.splitext(img_name)[0]
        mask_name = f"{base_name}_segmentation.png" 
        mask_path = os.path.join(self.mask_dir, mask_name)
        
        # 파일이 존재하는지 확인
        if not os.path.exists(mask_path) :
            raise FileNotFoundError(f"마스크 파일 없음 : {mask_path}")

        # 3. 이미지, 마스크 읽기
        # 이미지 BGR -> RGB 변환
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 마스크 읽기
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        # 4. 데이터 증강 적용
        if self.transform :
            augmented = self.transform(image = image, mask = mask)
            image = augmented['image']
            mask = augmented['mask']
            
        # 5. 정규화 및 Tensor 변환
        # 이진 값으로 정규화
        mask = mask / 255.0
        mask = np.expand_dims(mask, axis = -1) # 채널 차원 추가

        # NumPy 배열을 PyTorch 텐서로 변경
        image = torch.from_numpy(image).permute(2, 0, 1).float()
        mask = torch.from_numpy(mask).permute(2, 0, 1).float()
        
        # 0~1 사이로 정규화
        if image.max() > 1.0:
            image = image / 255.0

        return image, mask
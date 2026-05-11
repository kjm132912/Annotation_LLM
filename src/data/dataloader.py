import albumentations as A
from torch.utils.data import DataLoader
from src.data.dataset import ISICDataset
from src import config

def get_dataloader(image_dir, mask_dir, is_train = False) :
    # 1. 데이터 증강 파이프라인
    if is_train : # 학습용
        transform = A.Compose([
            A.Resize(config.IMAGE_SIZE, config.IMAGE_SIZE),
            A.HorizontalFlip(p = 0.5),
            A.VerticalFlip(p = 0.5),
            A.RandomRotate90(p = 0.5)])
    else :
        # 평가, 추론용
        transform = A.Compose([
            A.Resize(config.IMAGE_SIZE, config.IMAGE_SIZE)])

    # 2. Dataset 객체 생성
    dataset = ISICDataset(image_dir = image_dir, mask_dir = mask_dir, transform = transform)

    # 3. DataLoader 생성 및 반환
    dataloader = DataLoader(
        dataset, 
        batch_size = config.BATCH_SIZE, 
        shuffle = is_train, 
        num_workers = 4, # 데이터를 병렬로 불러와 병목 현상을 방지
        drop_last = False)

    return dataloader
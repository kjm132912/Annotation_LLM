import matplotlib.pyplot as plt
import numpy as np
import cv2
import os

class Visualizer :
    
    def __init__(self, output_dir = "reports/images") :
        # 결과 이미지를 저장할 폴더
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok = True)

    def _apply_mask_overlay(self, image : np.ndarray, mask : np.ndarray, color : tuple, alpha : float = 0.5) :
        # 마스크를 이미지와 같은 RGB 3채널로 확장
        color_mask = np.zeros_like(image, dtype = np.uint8)
        color_mask[mask > 0] = color

        # 마스크 영역만 반투명하게 합성
        overlay = cv2.addWeighted(image, 1.0, color_mask, alpha, 0)
        
        # 배경은 원본 그대로
        result = np.where(color_mask == 0, image, overlay)
        return result

    def plot_comparison(self, image : np.ndarray, gt_mask : np.ndarray, pred_mask : np.ndarray, filename : str, title : str = "Segmentation Result") :
        # 원본, 정답, 예측 이미지를 나란히 나열해 저장
        # Matplotlib 서브플롯
        fig, axes = plt.subplots(1, 3, figsize = (15, 5))
        fig.suptitle(title, fontsize = 16)

        # 1. 원본 이미지 시각화
        axes[0].imshow(image)
        axes[0].set_title("Original Image")
        axes[0].axis('off')

        # 2. Ground Truth 오버레이 시각화 - Green
        gt_overlay = self._apply_mask_overlay(image.copy(), gt_mask, color = (0, 255, 0))
        axes[1].imshow(gt_overlay)
        axes[1].set_title("Ground Truth (Green)")
        axes[1].axis('off')

        # 3. 예측 오버레이 시각화 - Red
        pred_overlay = self._apply_mask_overlay(image.copy(), pred_mask, color = (255, 0, 0))
        axes[2].imshow(pred_overlay)
        axes[2].set_title("Prediction (Red)")
        axes[2].axis('off')

        plt.tight_layout()
        
        # 파일 저장
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, dpi = 300)
        plt.close(fig) # 메모리 누수 방지
        
        print(f"시각화 결과 저장 완료 : {save_path}")
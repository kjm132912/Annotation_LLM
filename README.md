# Skin Lesion Analyzer: SAM & LLM 기반 의료 영상 진단 보조 시스템

## 프로젝트 개요
 이 프로젝트는 최신 비전 파운데이션 모델인 SAM(Segment Anything Model)과 LLM(Gemini 2.5 flash)을 결합하여, 
 피부 병변 이미지를 정밀하게 분석하고 환자 친화적인 진단 보조 리포트를 생성하는 멀티모달 AI 파이프라인입니다.

## 기술 스택
 Vision: Python, PyTorch, Meta SAM, OpenCV, Albumentations
 LLM & Orchestration: LangChain, GOOGLE Gemini 2.5 flash
 Dataset: ISIC 2018 Challenge

## 핵심 기능
 Zero-shot Segmentation : 별도의 학습 없이도 SAM을 활용하여 다양한 형태의 피부 병변 영역을 정밀하게 추출
 Morphological Feature Extraction : 추출된 마스크로부터 병변의 면적, 둘레, 경계 불규칙성(Irregularity Index) 등 임상적으로 유의미한 수치를 수학적으로 계산
 Medical Reporting: 수치화된 데이터를 Gemini 2.5 flash에 전달하여, 전문의의 관점에서 작성된 환자용 맞춤형 리포트를 자동 생성
 Comparative Evaluation: 전통적인 U-Net 모델(Baseline)과 SAM의 성능을 IoU 및 Dice Score를 통해 정량적으로 비교

## 파이프라인 구조
1. Data Preprocessing : 의료 영상 특화 Augmentation 및 마스크 전처리
2. Segmentation Analysis : SAM 추론 및 성능 비교 (IoU, Dice Score)
3. Feature Extraction : 병변의 면적, 불규칙성 등 정량적 통계 추출
4. Report Generation : 추출된 특징을 바탕으로 LLM 기반 진단 보조 리포트 생성

## 설치 및 실행 방법
1. 리포지토리 & Env 셋업
\`\`\`bash
git clone [repository-url]
cd Skin-Lesion-Analyzer
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
\`\`\`

2. API Key 설정
    .env 파일 생성 후 구글 AI스튜디어에서 발급 받은 키 입력
GOOGLE_API_KEY = "your_api_key"

3. 경로설정
    config.py에서 경로 설정

4. 실행
\`\`\`bash
python main.py
\`\`\`

## 결과
 Visual Overlay: 원본 이미지 위에 정답(Green)과 모델 예측(Red) 마스크를 시각화하여 분할 성능을 직관적으로 확인합니다.
 Quantitative Metrics
    IoU: 0.0.8612
    Dice Score: 0.9254
 Sample Report: 생성된 마스크의 '경계 불규칙성' 수치를 바탕으로 흑색종의 ABCD 룰을 적용한 전문적인 설명 문구를 생성합니다.
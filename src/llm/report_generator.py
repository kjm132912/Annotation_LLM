import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from src.llm.llm_prompt import REPORT_PROMPT_TEMPLATE
from src import config

class ReportGenerator :

    def __init__(self) :
        # 1. LangChain을 사용, Gemini 모델 초기화
        self.llm = ChatGoogleGenerativeAI(
            model = config.LLM_MODEL_NAME,
            temperature = 0.3,  # 안정적인 텍스트 생성을 유도
            google_api_key = config.GOOGLE_API_KEY)
        
        # 2. 프롬프트 템플릿 로드
        self.prompt = PromptTemplate(
            input_variables = ["area_pixels", "perimeter_pixels", "border_irregularity"],
            template = REPORT_PROMPT_TEMPLATE)
        
        # 3. LangChain 파이프라인 체인 구성
        self.chain = self.prompt | self.llm

    def generate(self, features : dict, save_filename : str = None) -> str :
        
        if features.get("status") != "Success" :    # 환부를 찾지 못한 경우 LLM 호출 생략
            return "병변 인식 불가. 더 선명한 이미지로 재시도하거나 전문의와 대면 진료를 권장합니다."

        print("환자용 진단 보조 리포트 작성중")
        
        # 4. LLM 체인 실행
        response = self.chain.invoke({
            "area_pixels" : features["area_pixels"],
            "perimeter_pixels" : features["perimeter_pixels"],
            "border_irregularity" : features["border_irregularity"]})
        
        report_text = response.content

        # 5. 리포트 텍스트 파일 저장
        if save_filename :
            os.makedirs(config.REPORT_DIR, exist_ok = True)
            file_path = os.path.join(config.REPORT_DIR, save_filename)
            
            with open(file_path, "w", encoding = "utf-8") as f :
                f.write(report_text)
            print(f"진단 리포트 저장 완료 : {file_path}")

        return report_text
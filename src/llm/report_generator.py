import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_chroma import Chroma  # [추가] RAG 벡터 DB
from langchain_community.embeddings import HuggingFaceEmbeddings  # [추가] 임베딩 모델
from src.llm.llm_prompt import REPORT_PROMPT_TEMPLATE
from src import config

class ReportGenerator:

    def __init__(self):
        # 1. LangChain을 사용, Gemini 모델 초기화
        self.llm = ChatGoogleGenerativeAI(
            model = config.LLM_MODEL_NAME,
            temperature = 0.3,  # 안정적인 텍스트 생성을 유도
            google_api_key = config.GOOGLE_API_KEY)
        
        # [추가] 2. RAG 벡터 DB 초기화 (클래스 생성 시 1번만 로드하여 속도 최적화)
        print(" RAG 의료 지식 데이터베이스 로드")
        self.embedding_model = HuggingFaceEmbeddings(model_name = "jhgan/ko-sroberta-multitask")
        self.vectorstore = Chroma(
            persist_directory = "chroma_db",
            embedding_function = self.embedding_model)
        
        # 3. 프롬프트 템플릿 로드 (rag_context 변수 추가)
        self.prompt = PromptTemplate(
            # [수정] input_variables에 'rag_context'를 추가했습니다.
            input_variables = ["area_pixels", "perimeter_pixels", "border_irregularity", "rag_context"],
            template = REPORT_PROMPT_TEMPLATE)
        
        # 4. LangChain 파이프라인 체인 구성
        self.chain = self.prompt | self.llm

    def generate(self, features: dict, save_filename: str = None) -> str:
        
        if features.get("status") != "Success":    # 환부를 찾지 못한 경우 LLM 호출 생략
            return "병변 인식 불가. 더 선명한 이미지로 재시도하거나 전문의와 대면 진료를 권장합니다."

        print("진단 보조 리포트 작성중")
        
        # [추가] 5. RAG 검색을 위한 쿼리 변환 (Query Transformation)
        border_irregularity = features["border_irregularity"]
        
        # 비전 수치를 의학적 검색 키워드로 번역
        if border_irregularity > 1.5:
            search_query = "경계가 불규칙하고 비대칭성을 보이는 피부 병변, 악성 흑색종 의심 증상 및 ABCD 규칙"
        else:
            search_query = "경계가 뚜렷하고 대칭적인 양성 피부 종양, 멜라닌세포 모반 특징"

        # 벡터 DB에서 관련 문서를 검색 (상위 2개)
        retrieved_docs = self.vectorstore.similarity_search(search_query, k = 2)
        
        # 검색된 문서를 하나의 문자열로 합침
        rag_context = "\n\n".join([doc.page_content for doc in retrieved_docs])
        print(" [RAG] 관련 의학 지식 검색 완료")
        
        # 6. LLM 체인 실행 (합쳐진 rag_context를 함께 주입)
        response = self.chain.invoke({
            "area_pixels" : features["area_pixels"],
            "perimeter_pixels" : features["perimeter_pixels"],
            "border_irregularity" : border_irregularity,
            "rag_context" : rag_context,
            "confidence_score" : features["confidence_score"],
            "is_uncertain" : features["is_uncertain"]})  # [추가] 검색된 교과서 지식을 LLM에 전달
        
        report_text = response.content

        # 7. 리포트 텍스트 파일 저장
        if save_filename:
            os.makedirs(config.REPORT_DIR, exist_ok=True)
            file_path = os.path.join(config.REPORT_DIR, save_filename)
            
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(report_text)
            print(f"진단 리포트 저장 완료: {file_path}")

        return report_text
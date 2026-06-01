import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# 경로 설정
DATA_PATH = "D:/Project/Annotation_LLM/data/medical_knowledge.md"
CHROMA_PERSIST_DIR = "chroma_db"

def build_medical_rag():
    print("[1/4] 의료 문서 로드")
    with open(DATA_PATH, "r", encoding = "utf-8") as f:
        doc_text = f.read()

    print("[2/4] 헤더 기준으로 문서 청킹")
    # 1차 : 헤더 기준으로 분할
    # 이렇게 하면 '악성 흑색종'의 '증상'이라는 문맥(Context)이 유지됨.
    headers_to_split_on = [
        ("#", "disease_category"),  # 예: 피부암
        ("##", "disease_name"),     # 예: 악성 흑색종
        ("###", "section"), ]        # 예: 주요 증상 및 형태학적 특징
    
    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on = headers_to_split_on)
    md_header_splits = markdown_splitter.split_text(doc_text)

    # 2차 : 너무 길면 토큰 제한에 걸리지 않게 글자 수 기반으로 한 번 더 분할
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 500,     # 1청크당 최대 500자
        chunk_overlap = 50)    # 문맥이 끊기지 않게 50자씩 겹치게 분할
    
    final_splits = text_splitter.split_documents(md_header_splits)
    
    print(f"-> 총 {len(final_splits)}개의 청크가 생성되었습니다.")

    print("[3/4] 임베딩 모델 로드 (한국어 최적화 모델)")
    # 한국어 처리에 성능이 좋은 오픈소스 임베딩 모델 사용 (무료, 로컬 동작)
    embedding_model = HuggingFaceEmbeddings(model_name = "jhgan/ko-sroberta-multitask")

    print("[4/4] ChromaDB에 벡터 저장 중...")
    # 분할된 문서 조각들을 임베딩하여 로컬 폴더(chroma_db)에 저장
    vectorstore = Chroma.from_documents(
        documents = final_splits,
        embedding = embedding_model,
        persist_directory = CHROMA_PERSIST_DIR)
    print(f"벡터 데이터베이스가 '{CHROMA_PERSIST_DIR}' 폴더에 구축되었습니다.")

if __name__ == "__main__":
    # 파일 실행 시 DB 구축 시작
    if not os.path.exists(DATA_PATH):
        print(f"[에러] {DATA_PATH} 파일이 없습니다. 먼저 마크다운 파일을 생성해 주세요.")
    else:
        build_medical_rag()
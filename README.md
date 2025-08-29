네, 요청하신 내용을 바탕으로 LangGraph를 이용한 유튜브 영상 에이전트 프로젝트의 `README.md` 파일을 작성해 드리겠습니다.

-----

# LangGraph를 이용한 YouTube 영상 분석 및 Q\&A 에이전트

**LangGraph**를 기반으로 특정 YouTube 채널의 최신 영상을 분석하고, 해당 영상 내용에 대해 사용자와 심층적인 질의응답을 수행하는 RAG(검색 증강 생성) 에이전트 프로젝트입니다.

## 📋 주요 기능

1.  **🤖 채널 검색 및 선택 에이전트**: 사용자가 원하는 YouTube 채널을 검색하고 선택할 수 있습니다.
2.  **📈 최신 영상 정보 추출**: 선택된 채널의 가장 최근 영상 1개에 대한 기본 정보(제목, 썸네일, URL)를 가져옵니다.
3.  **✍️ 영상 스크립트 처리 및 저장**:
      * `youtube-transcript-api`를 사용해 영상의 전체 스크립트(자막)를 추출합니다.
      * 스크립트를 **Recursive Chunking**하여 분할하고, 각 chunk에 타임스탬프(`timestamp`)를 메타데이터로 포함합니다.
      * 처리된 chunk들은 벡터 데이터베이스(`langchain-chroma`)에 저장됩니다.
4.  **📑 구간별 요약 에이전트**: 벡터 DB에 저장된 각 chunk를 LLM을 통해 요약하고, 해당 내용의 시작과 끝 타임스탬프(`start`, `end`)와 함께 제공합니다.
5.  **💬 RAG 기반 Q\&A 에이전트**:
      * 영상 내용에 대해 사용자와 **멀티턴(Multi-turn)** 대화를 지원합니다.
      * 답변 생성 시, 근거가 된 스크립트의 **타임스탬프와 원본 대사**를 출처로 함께 제시하여 신뢰도를 높입니다.

-----

## 🛠️ 아키텍처 및 핵심 기술

본 프로젝트는 LangChain과 LangGraph의 최신 기술 스택을 적극적으로 활용하여 모듈화되고 확장 가능한 에이전트 워크플로우를 구성합니다.

### LangGraph 워크플로우

상태 머신(State Machine) 기반의 LangGraph를 통해 전체 프로세스를 노드(Node)와 엣지(Edge)로 구성하여, 데이터의 흐름과 에이전트의 동작을 명확하게 시각화하고 제어합니다.

```mermaid
graph TD
    A[Start] --> B(채널 검색 에이전트);
    B --> C{채널 선택};
    C --> D(최신 영상 정보 추출);
    D --> E(스크립트 추출 및 처리);
    E --> F(Semantic Chunking 및 VectorDB 저장);
    F --> G(구간별 요약 생성);
    G --> H{Q&A 준비 완료};
    H --> I(사용자 질문 입력);
    I --> J(Query Reformulation);
    J --> K(Hybrid Search Retriever);
    K --> L(LLM 답변 생성);
    L --> M[답변 및 출처 제공];
    M --> I;
```

### RAG 파이프라인

정확하고 풍부한 답변 생성을 위해 고도화된 RAG 파이프라인을 채택했습니다.

  * **Query Reformulation (질의 재구성)**

      * 사용자의 초기 질문을 더 효과적으로 검색할 수 있도록 내부적으로 재구성합니다.
      * 적용 기법: 동의어 추가, 구체적인 키워드 포함, 관련 개념으로의 확장 등을 통해 검색 성능을 극대화합니다.

  * **Hybrid Search (하이브리드 검색)**

      * \*\*`EnsembleRetriever`\*\*를 사용하여 두 가지 검색 방식의 장점을 결합합니다.
      * **키워드 기반 검색 (BM25)**: 사용자의 질문에 포함된 명시적 키워드와 정확히 일치하는 부분을 효과적으로 찾아냅니다.
      * **벡터 기반 검색 (Vector Search)**: 질문의 의미적, 문맥적 유사성을 파악하여 관련성이 높은 스크립트 chunk를 찾아냅니다.

### 모델 추상화 및 Fallback 시스템

LLM 및 임베딩 모델을 추상화하여 유연하게 교체할 수 있도록 설계했으며, 안정적인 서비스 운영을 위해 Fallback 시스템을 도입했습니다.

  * **기본 모델 (Primary)**

      * **LLM**: `gemini-2.5-flash` (from `langchain_google_genai`)
      * **Embedding**: `text-embedding-3-small` (from `langchain_openai`)

  * **백업 모델 (Fallback)**

      * **LLM**: `qwen2.5:0.5b` (from `ChatOllama`)
      * **Embedding**: `bge-m3` (from `OllamaEmbeddings`)
      * `primary_model.with_fallbacks([fallback_model])` 구문을 활용하여 기본 모델 호출 실패 시 백업 모델이 자동으로 실행되도록 구성합니다.

### LangSmith Tracing

**LangSmith**와의 연동을 통해 에이전트의 모든 실행 단계, LLM 호출, 중간 결과 등을 추적하고 디버깅합니다. 이를 통해 성능 병목 현상을 분석하고 전체 워크플로우를 최적화할 수 있습니다.

-----

## 📚 기술 스택

  * **Orchestration**: `LangGraph`, `LangChain`
  * **LLM & Embedding**: `langchain-google-genai`, `langchain-openai`, `langchain-ollama`
  * **Vector Database**: `langchain-chroma`
  * **Tools**: `google-api-python-client`(유튜브 영상 정보), `youtube-transcript-api`(자막 다운로드)
  * **Observability**: `LangSmith`

-----

## 🚀 설치 및 실행

### 1\. 프로젝트 클론

```bash
git clone https://github.com/agentplanningdata/YoutubeSummary.git
cd YoutubeSummary
```

### 2\. 가상 환경 설정 및 의존성 설치

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3\. 환경 변수 설정

`.env.example` 파일을 복사하여 `.env` 파일을 생성하고, 아래의 API 키 및 설정 값을 입력합니다.

```env
# .env
GOOGLE_API_KEY="your-google-api-key"
OPENAI_API_KEY="your-openai-api-key"

# LangSmith Tracing 설정 (선택)
LANGSMITH_TRACING=true
LANGSMITH_API_KEY="your-langsmith-api-key"
LANGSMITH_PROJECT="youtube-summary-ai"
```

### 4\. Ollama 설정 (Fallback 모델용)

로컬 환경에 [Ollama](https://ollama.com/)를 설치하고, Fallback 모델을 미리 다운로드합니다.

```bash
ollama pull qwen2.5:0.5b
ollama pull bge-m3
```

### 5\. 에이전트 실행

```bash
python main.py
```

### 6\. streamlit 실행

```bash
python -m streamlit run streamlit_app.py

# localhost 환경
python -m streamlit run streamlit_app.py --server.address=localhost
```


-----

-----

## 📈 현재 프로젝트 진행 상황

### ✅ 완료된 작업
- [x] **기본 프로젝트 구조 설정** 
- [x] **YouTube API 유틸리티 클래스** (`YouTubeAPI`, `ChannelManager`)
- [x] **채널 검색 및 선택 기능** (API 키 기반 + Fallback)
- [x] **최신 영상 정보 추출 기능**
- [x] **자막 추출 기능** (youtube-transcript-api 연동)
- [x] **LangGraph 워크플로우 구현** (graph.py, nodes.py, state.py)
- [x] **RAG 파이프라인 구현** (Query Reformulation, Hybrid Search)
- [x] **벡터 데이터베이스 연동** (ChromaDB)
- [x] **LLM 모델 연동** (Gemini, OpenAI, Ollama Fallback 시스템)
- [x] **텍스트 청킹 및 요약 기능** (RecursiveCharacterTextSplitter)
- [x] **캐싱 시스템** (자막, 청크, 요약 캐싱)
- [x] **Streamlit 웹 UI** (전체 워크플로우 지원)
- [x] **LangSmith 트레이싱** (워크플로우 모니터링 및 디버깅)


## 데모

![메인 화면](images/screenshot_1.png)
-----
![구간 별 요약](images/screenshot_2.png)




## To-Do

- [ ] **다중 영상 지원**: 재생목록 분석 기능
- [ ] **핵심 요약**: 5개의 핵심 구간
- [ ] **검색 고도화**: 검색 성능 향상

- [ ] **텔레그램 봇 연동**: 텔레그램 봇을 연동하여 구독한 채널의 새로운 영상 업로드 시 요약과 Q&A

![텔레그램 봇](images/screenshot_3.png)
-----




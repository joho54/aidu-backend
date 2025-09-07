import base64
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
from openai import OpenAI
import os
from dotenv import load_dotenv

# .env 파일에서 환경변수 로드
load_dotenv()

# OpenAI 클라이언트 초기화
api_key = os.getenv('OPENAI_API')
if not api_key:
    raise ValueError("OPENAI_API 환경변수가 설정되지 않았습니다.")

client = OpenAI(api_key=api_key)

# FastAPI 앱 생성
app = FastAPI(
    title="Image Analysis API",
    description="OpenAI GPT-4 Vision을 사용한 이미지 분석 API",
    version="1.0.0"
)

# 이미지 분석 요청 모델 정의
class ImageAnalysisRequest(BaseModel):
    base64_image: str
    prompt: str = "이 이미지에 대해 설명해줘."

# 이미지 분석 응답 모델 정의
class ImageAnalysisResponse(BaseModel):
    analysis: str
    success: bool
    
class ChatbotRequest(BaseModel):
    messages: list
    
# 챗봇 응답 모델 정의    
class ChatbotResponse(BaseModel):
    message: str
    success: bool

@app.get("/")
async def root():
    return {"message": "Image Analysis API에 오신 것을 환영합니다!"}

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

@app.post("/analyze-image", response_model=ImageAnalysisResponse)
async def analyze_image(request: ImageAnalysisRequest):
    try:
        # base64 이미지 데이터 검증
        if not request.base64_image:
            raise HTTPException(status_code=400, detail="이미지 데이터가 제공되지 않았습니다.")
        
        # OpenAI API 호출
        response = client.chat.completions.create(
            model="gpt-4.1",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": request.prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{request.base64_image}"
                            }
                        }
                    ]
                }
            ],
            max_tokens=1000
        )
        
        # 응답 추출
        analysis_result = response.choices[0].message.content
        
        return ImageAnalysisResponse(
            analysis=analysis_result,
            success=True
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"이미지 분석 중 오류가 발생했습니다: {str(e)}")

@app.post('/chatbot', response_model=ChatbotResponse)
async def send_chat(request: ChatbotRequest):
    try:
        print(request.messages)
        # 요청 메시지가 딕셔너리 배열인지 검증 및 변환
        if not isinstance(request.messages, list) or not all(isinstance(m, dict) for m in request.messages):
            raise HTTPException(status_code=400, detail="messages는 role과 content를 가진 딕셔너리의 배열이어야 합니다.")

        api_messages = []
        
        # 기존 메시지들을 복사하면서 시스템 메시지가 있는지 확인
        has_system_message = False
        for message in request.messages:
            role = message.get("role")
            content = message.get("content")
            if role not in {"system", "user", "assistant"} or not isinstance(content, str):
                raise HTTPException(status_code=400, detail="각 message는 role(system|user|assistant)과 문자열 content를 포함해야 합니다.")
            
            if role == "system":
                has_system_message = True
            
            api_messages.append({"role": role, "content": content})
        
        # 시스템 메시지가 없으면 기본 챗봇 시스템 메시지 추가
        if not has_system_message:
            system_prompt = """당신은 도움이 되고 친근한 AI 어시스턴트입니다. 
사용자의 질문에 정확하고 유용한 답변을 제공하되, 대화의 맥락을 고려하여 자연스럽게 응답해주세요.
한국어로 대화하며, 필요시 예시나 설명을 포함하여 이해하기 쉽게 답변해주세요."""
            api_messages.insert(0, {"role": "system", "content": system_prompt})
        
        # OpenAI api 호출
        response = client.chat.completions.create(
            model='gpt-4o-mini',  # 올바른 모델명 사용
            messages=api_messages,
            max_tokens=1000,
            temperature=0.7,  # 창의성과 일관성의 균형
            top_p=0.9
        )
        chat_response = response.choices[0].message.content
        print('[send_chat] chat result:', chat_response)
        return ChatbotResponse(
            message=chat_response,
            success=True
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"채팅 처리 중 오류가 발생했습니다: {str(e)}")

    

# 로컬 개발용 실행 코드
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
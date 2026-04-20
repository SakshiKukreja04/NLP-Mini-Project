"""LangChain-based Document Chatbot and MCQ Generation"""

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from langchain.schema import Document
import json
from typing import List, Dict, Tuple
import PyPDF2
import io


class DocumentChatbot:
    """Document-aware chatbot using LangChain and Google Gemini"""
    
    def __init__(self, api_key: str, model_name: str = "gemini-2.5-flash"):
        """
        Initialize the chatbot
        
        Args:
            api_key: Google AI API key
            model_name: LLM model to use
        """
        self.api_key = api_key
        self.model_name = model_name
        self.llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=0.7,
            top_p=0.95
        )
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=api_key
        )
        self.vector_store = None
        self.chain = None
        self._setup_chain()
    
    def _setup_chain(self):
        """Setup the QA chain"""
        prompt_template = """You are a helpful assistant. Based on the provided context, answer the user's question.
        
Context:
{context}

Question: {question}

Answer: """
        
        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        self.chain = load_qa_chain(
            self.llm,
            chain_type="stuff",
            prompt=PROMPT
        )
    
    def add_document_text(self, text: str, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Add document text to the chatbot
        
        Args:
            text: Document text
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """
        # Split text into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_text(text)
        
        # Create documents
        documents = [Document(page_content=chunk, metadata={"source": "uploaded_text"}) for chunk in chunks]
        
        # Create vector store
        self.vector_store = FAISS.from_documents(documents, self.embeddings)
        
        return len(documents)
    
    def add_pdf(self, pdf_file) -> Tuple[int, str]:
        """
        Extract and add PDF content to the chatbot
        
        Args:
            pdf_file: PDF file object or path
            
        Returns:
            Tuple of (num_chunks, full_text)
        """
        try:
            # Read PDF
            if isinstance(pdf_file, str):
                with open(pdf_file, 'rb') as f:
                    pdf_reader = PyPDF2.PdfReader(f)
            else:
                pdf_reader = PyPDF2.PdfReader(pdf_file)
            
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text()
            
            # Add to chatbot
            num_chunks = self.add_document_text(text)
            
            return num_chunks, text
        except Exception as e:
            raise Exception(f"Error processing PDF: {str(e)}")
    
    def query(self, question: str, k: int = 4) -> Dict[str, str]:
        """
        Query the document
        
        Args:
            question: User question
            k: Number of relevant chunks to retrieve
            
        Returns:
            Dictionary with answer and source information
        """
        if self.vector_store is None:
            return {
                "answer": "❌ No documents loaded. Please upload a document first.",
                "sources": []
            }
        
        try:
            # Retrieve relevant documents
            docs = self.vector_store.similarity_search(question, k=k)
            
            if not docs:
                return {
                    "answer": "No relevant information found in the documents.",
                    "sources": []
                }
            
            # Generate answer
            response = self.chain.run(
                input_documents=docs,
                question=question
            )
            
            return {
                "answer": response,
                "sources": [doc.page_content[:100] + "..." for doc in docs]
            }
        except Exception as e:
            return {
                "answer": f"❌ Error generating answer: {str(e)}",
                "sources": []
            }
    
    def get_summary(self) -> str:
        """Get summary of loaded documents"""
        if self.vector_store is None:
            return "No documents loaded"
        
        try:
            # Query for summary
            summary_prompt = """Based on the provided documents, give a brief 2-3 sentence summary of the main topics covered."""
            result = self.query(summary_prompt, k=5)
            return result["answer"]
        except Exception as e:
            return f"Could not generate summary: {str(e)}"


class MCQGenerator:
    """Generate Multiple Choice Questions using LLM"""
    
    def __init__(self, api_key: str, model_name: str = "gemini-2.5-flash"):
        """
        Initialize MCQ generator
        
        Args:
            api_key: Google AI API key
            model_name: LLM model to use
        """
        self.api_key = api_key
        self.model_name = model_name
        self.llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=0.5,
            top_p=0.95
        )
    
    def generate_mcq(self, text: str, num_questions: int = 5, difficulty: str = "medium") -> List[Dict]:
        """
        Generate MCQs from text
        
        Args:
            text: Source text for MCQ generation
            num_questions: Number of questions to generate
            difficulty: Difficulty level (easy, medium, hard)
            
        Returns:
            List of MCQ dictionaries
        """
        prompt = f"""Based on the following text, generate {num_questions} multiple choice questions with difficulty level '{difficulty}'.

For each question, provide:
1. The question
2. Four options (A, B, C, D)
3. The correct answer
4. Explanation

Format as JSON array like this:
[
  {{
    "question": "What is...",
    "options": {{"A": "Option 1", "B": "Option 2", "C": "Option 3", "D": "Option 4"}},
    "correct_answer": "B",
    "explanation": "Because..."
  }}
]

Text:
{text}

Generate MCQs:"""
        
        try:
            response = self.llm.invoke(prompt)
            response_text = response.content
            
            # Extract JSON from response
            try:
                # Try to find JSON in response
                import re
                json_match = re.search(r'\[.*\]', response_text, re.DOTALL)
                if json_match:
                    mcqs = json.loads(json_match.group())
                    return mcqs
            except:
                pass
            
            # If JSON parsing fails, return raw response
            return [{
                "question": "MCQ Generation Result",
                "options": {"A": "", "B": "", "C": "", "D": ""},
                "correct_answer": "A",
                "explanation": response_text
            }]
            
        except Exception as e:
            return [{
                "question": "Error",
                "options": {"A": "", "B": "", "C": "", "D": ""},
                "correct_answer": "A",
                "explanation": f"Error generating MCQ: {str(e)}"
            }]
    
    def generate_quiz_json(self, text: str, num_questions: int = 5) -> str:
        """
        Generate quiz as JSON string
        
        Args:
            text: Source text
            num_questions: Number of questions
            
        Returns:
            JSON string of quiz
        """
        mcqs = self.generate_mcq(text, num_questions)
        return json.dumps(mcqs, indent=2)


class ReviewAnalyzer:
    """Analyze reviews and generate insights using LLM"""
    
    def __init__(self, api_key: str, model_name: str = "gemini-2.5-flash"):
        """
        Initialize review analyzer
        
        Args:
            api_key: Google AI API key
            model_name: LLM model to use
        """
        self.api_key = api_key
        self.model_name = model_name
        self.llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=0.7
        )
    
    def analyze_sentiment(self, review: str) -> Dict[str, str]:
        """
        Analyze sentiment of a review
        
        Args:
            review: Review text
            
        Returns:
            Dictionary with sentiment, score, and key points
        """
        prompt = f"""Analyze the sentiment of this review. Provide:
        1. Overall Sentiment (Positive/Negative/Neutral)
        2. Confidence Score (0-100)
        3. Key Positive Points (if any)
        4. Key Negative Points (if any)
        5. Brief Summary

Review: {review}

Provide response in JSON format."""
        
        try:
            response = self.llm.invoke(prompt)
            return {
                "analysis": response.content,
                "status": "✅ Analysis Complete"
            }
        except Exception as e:
            return {
                "analysis": f"Error analyzing review: {str(e)}",
                "status": "❌ Error"
            }
    
    def extract_topics(self, reviews: List[str]) -> Dict[str, int]:
        """
        Extract main topics from multiple reviews
        
        Args:
            reviews: List of review texts
            
        Returns:
            Dictionary with topics and frequency
        """
        combined_text = "\n".join(reviews)
        
        prompt = f"""Extract the top 10 main topics/themes from these reviews and count how many reviews mention each topic.

Reviews:
{combined_text}

Return as JSON with format: {{"topic": count, ...}}"""
        
        try:
            response = self.llm.invoke(prompt)
            import re
            json_match = re.search(r'\{{.*\}}', response.content, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except:
            pass
        
        return {"analysis": response.content}

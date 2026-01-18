from resume_reviewer.crew import ResumeReviewCrew

from langfuse import get_client
from openinference.instrumentation.crewai import CrewAIInstrumentor
 
langfuse = get_client()
CrewAIInstrumentor().instrument(skip_dep_check=True)
 
# Verify connection
if langfuse.auth_check():
    print("Langfuse client is authenticated and ready!")
else:
    print("Authentication failed. Please check your credentials and host.")
 
 
def run():
    
    job_description="""
                     Jd: Designs multi-agent workflows, LLM+tool integrations, and end-to-end orc.
                     Implements RAG pipelines, MCP skills, and evaluation loops. Uses GenAI for flow 
                     simulation, prompt tuning, reliability, trace.Tech: LangChain/LlamaIndex, 
                     Langgraph, MCP, vector DBs, RAG patterns, knowledge graphs, Python/FastAPI, 
                     API integration, eval frameworks.
                    """
                    
    resume = """
            PRASHNATH
GenAI Engineer | LLM & RAG Specialist | Enterprise AI Applications
• Loca&on : Hyderabad, India
• GitHub: prashanth-alugo7u
• Email : alugo7uprashanth@gmail.com
• LinkedIn: h7ps://www.linkedin.com/in/prashanth-gen
• Phone number : +91 8247787280
PROFESSIONAL SUMMARY
GenAI Engineer with around 4 years of professional experience building enterprise-grade AI
applications powered by Large Language Models (LLMs). Specialized in Retrieval-Augmented
Generation (RAG), AI agents, and domain-specific conversational systems. Proven experience
delivering EMM-focused GenAI solutions for IT administrators, policy interpretation, and
enterprise support workflows. Strong expertise in Python, FastAPI, LangChain, Langgraph,
Vector databases, and production-ready AI architectures.
CORE SKILLS
Programming & Backend
• Python, FastAPI, REST APIs, Java
Generative AI
• Large Language Models (LLMs)
• Prompt Engineering
• Retrieval-Augmented Generation (RAG)
• LangChain, Langgraph
• LLM Agents
Vector & AI Systems
• Embeddings
• FAISS, Chroma
• Context Management & Chunking Strategies
AI Engineering
• Prompt Optimization & Evaluation
• Source-grounded Responses
• Cost & Latency Optimization
Deployment
• Docker
• Cloud Platforms (AWS)
PROFESSIONAL EXPERIENCE
GenAI Engineer – Enterprise AI Applications
(3 Years 11 Months)
• Designed and developed LLM-powered enterprise applications focused on automation,
knowledge retrieval, and intelligent decision support.
• Built Retrieval-Augmented Generation (RAG) pipelines using domain-specific enterprise
documentation to deliver accurate, context-aware responses.
• Developed GenAI chatbots for EMM platforms, assisting IT administrators with device
policies, compliance issues, and troubleshooting workflows.
• Implemented vector search systems using FAISS and Chroma to enable semantic
knowledge retrieval at scale.
• Designed structured prompt strategies for policy explanation, incident summarisation,
and remediation guidance.
• Built scalable AI backend services using Python and FastAPI to support production GenAI
workloads.
• Optimised prompts and system architecture to reduce hallucinations, improve response
accuracy, and control token usage.
KEY GENAI PROJECTS
EMM Enterprise Support Chatbot (GenAI | RAG)
• Built a domain-specific GenAI chatbot for an Enterprise Mobility Management (EMM)
platform to support IT administrators.
• Implemented RAG using enterprise policies, admin guides, and troubleshooting
manuals.
• Delivered source-grounded responses for compliance violations, enrolment issues, and
policy explanations.
• Improved support efficiency by automating enterprise knowledge access.
Tech: Python, FastAPI, LangChain, FAISS, OpenAI
Enterprise Knowledge Chatbot (RAG System)
• Developed a document-based conversational AI system for enterprise knowledge retrieval.
• Implemented advanced chunking, metadata filtering, and vector similarity search.
• Enabled accurate question answering with cited sources.
Tech: Python, Chroma, LLM APIs
AI Resume Analyzer & Job Matcher
• Built an AI system to analyze resumes and match them against job descriptions.
• Used embeddings and LLM reasoning to calculate job-fit scores and generate improvement
suggestions.
• Delivered structured, actionable feedback using prompt engineering.
Tech: Python, LangChain, Embeddings
Multi-Tool LLM Agent System
• Designed an autonomous LLM agent capable of selecting and executing tools dynamically.
• Implemented function calling and reasoning-based task planning for complex user
queries.
Tech: Python, LangChain Agents, LLM APIs
Prompt Evaluation & Optimization Framework
• Created a benchmarking framework to evaluate prompt accuracy, latency, and cost.
• Performed A/B testing to optimize prompt structures and reduce response inconsistency.
Tech: Python, LLM APIs
EDUCATION
Bachelor’s Degree
Civil Engineering — CMR Technical Campus,Hyderabad (2020)
CERTIFICATIONS
• Programming for Everybody (Python) - University of Michigan, Coursera (May 2021)
Verify : https://coursera.org/verify/LHF36QH8H77Y
• Java (Basic) Certification - HackerRank (Nov 2021)
Verify : https://www.hackerrank.com/certificates/D0F33D05B6D8
    
            """
                    
    inputs = {
        'resume_text': resume,
        'job_description_text':job_description
    
    }
    with langfuse.start_as_current_observation(as_type="span", name="crewai-trace_for_resume_reviewer"):
        ResumeReviewCrew().crew().kickoff(inputs=inputs)

# if __name__ == "__main__":
#     run()

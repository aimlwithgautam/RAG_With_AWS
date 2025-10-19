import os
import boto3
from dotenv import load_dotenv
from langchain_aws import BedrockEmbeddings, BedrockLLM

# Load environment variables
load_dotenv()

# AWS Region Configuration
AWS_REGION = os.getenv("AWS_DEFAULT_REGION", "us-east-1")

# Initialize Bedrock Client
def get_bedrock_client():
    """Initialize and return AWS Bedrock runtime client"""
    return boto3.client(
        service_name="bedrock-runtime",
        region_name=AWS_REGION
    )

# Initialize Bedrock Embeddings
def get_bedrock_embeddings():
    """Initialize and return Bedrock Embeddings model"""
    client = get_bedrock_client()
    return BedrockEmbeddings(
        model_id="amazon.titan-embed-text-v2:0",
        client=client
    )

# Get Titan LLM
def get_titan_llm():
    """Get Amazon Titan Text Express LLM"""
    client = get_bedrock_client()
    return BedrockLLM(
        model_id="amazon.titan-text-express-v1",
        client=client,
        model_kwargs={
            "maxTokenCount": 512,
            "temperature": 0.7,
            "topP": 0.9
        }
    )

# Get Llama3 LLM
def get_llama3_llm():
    """Get Meta Llama3 70B LLM"""
    client = get_bedrock_client()
    return BedrockLLM(
        model_id="meta.llama3-70b-instruct-v1:0",
        client=client,
        model_kwargs={
            "max_gen_len": 512,
            "temperature": 0.7
        }
    )
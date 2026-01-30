from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()

# OpenAI Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = ""

# MongoDB URI (used by multiple services)
MONGODB_URI = os.getenv("MONGO_URI")

# NEW: Databases for fetching teaching content based on quiz type
HANDRAISE_DB_NAME = os.getenv("HANDRAISE_DB_NAME", "")
STUDENTPANEL_DB_NAME = os.getenv("STUDENTPANEL_DB_NAME", "")

# Quiz Response Storage (Hand-raise Quiz)
# Note: This uses 'sastra_quiz' DB as per the original code's logic for response storage.
SPECIFIC_DATABASE_NAME = ""
SPECIFIC_RESPONSES_COLLECTION_NAME = ""

# Quiz Response Storage (Student Panel Quiz)
STUDENT_QUIZ_DATABASE_NAME = ""
STUDENT_QUIZ_SESSIONS_COLLECTION_NAME = ""

# Student Embeddings PostgreSQL Configuration
POSTGRES_USER = os.getenv("DB_USER")
POSTGRES_PASSWORD = os.getenv("DB_PASSWORD")
POSTGRES_HOST = os.getenv("DB_HOST")
POSTGRES_PORT = os.getenv("DB_PORT", "")
POSTGRES_DB = os.getenv("DB_NAME")
SCHEMA = os.getenv("SCHEMA", "")

import os

# Тесты не должны отправлять трейсы, даже если в .env включён LangSmith.
os.environ["LANGSMITH_TRACING"] = "false"

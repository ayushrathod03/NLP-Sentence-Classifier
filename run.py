import uvicorn
import os

if __name__ == "__main__":
    print("Starting NLP Sentence Classification App server...")
    # Port 8000, reload=True for active code development
    uvicorn.run("src.app:app", host="127.0.0.1", port=8000, reload=True)

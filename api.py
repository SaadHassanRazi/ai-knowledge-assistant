from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from typing import Optional, Dict, Any
import os
import json



from main import chain, vectorstore



# Create static directory if it doesn't exist
os.makedirs("static", exist_ok=True)
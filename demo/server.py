import json
import queue
import threading
import traceback
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pathlib import Path
from pydantic import BaseModel, Field
from demo.engine import Engine

app=FastAPI(docs_url=None,redoc_url=None)
engine=Engine()
busy=threading.Lock()


class Request(BaseModel):
    mode: Literal['search','latent','compare']
    question: str=Field(min_length=1,max_length=500)


@app.get('/')
def home():
    return HTMLResponse(Path('visualizer/index.html').read_text().replace('data-live="no"','data-live="yes"'))


@app.post('/run')
def run(req:Request):
    if not req.question.strip():
        raise HTTPException(400,'Enter a question.')
    if not busy.acquire(blocking=False):
        raise HTTPException(409,'GPU busy. Try again shortly.')
    events=queue.Queue()

    def worker():
        try:
            modes=['search','latent'] if req.mode=='compare' else [req.mode]
            for mode in modes:
                def emit(label,value,elapsed):
                    events.put(json.dumps([mode,label,value,elapsed])+'\n')
                try:
                    engine.run(mode,req.question.strip(),emit)
                except Exception:
                    traceback.print_exc()
                    emit('Error','Inference failed. Check the server log.',0)
        finally:
            busy.release()
            events.put(None)

    threading.Thread(target=worker,daemon=True).start()
    return StreamingResponse(iter(events.get,None),media_type='application/x-ndjson')

import os
import io
import json
import uuid
import chromadb
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from openai import OpenAI
from pypdf import PdfReader

# 1. Load environment variables
load_dotenv(override=True)
client = OpenAI(
	base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
	api_key=os.getenv("GEMINI_API_KEY"),
)

# 2. Persistent ChromaDB
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="ops_sop")

# Seed default SOP once if empty
if collection.count() == 0:
	collection.upsert(
		ids=["s1", "s2", "s3"],
		documents=[
			"Standard air freight from Hong Kong to Bengaluru takes 7 to 10 business days. Express courier takes 3 to 5 business days at a 35% premium.",
			"Every gaming peripheral has a 12-month warranty. RMA claims require an invoice number and a 15-second video showing the defect.",
			"Gaming mice are $22/unit and keyboards are $45/unit. Orders of 50+ units get a 15% bulk discount; 150+ units get 22% off plus free Bengaluru delivery."
		],
		metadatas=[
			{"source": "default_sop"},
			{"source": "default_sop"},
			{"source": "default_sop"}
		]
	)

# Helper: Split long text into overlapping chunks
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
	chunks = []
	start = 0
	while start < len(text):
		end = start + chunk_size
		chunk = text[start:end].strip()
		if chunk:
			chunks.append(chunk)
		start += chunk_size - overlap
	return chunks

# 3. Tools
def search_sop(query: str) -> str:
	results = collection.query(query_texts=[query], n_results=3)
	docs = results["documents"][0] if results["documents"] else []
	metas = results["metadatas"][0] if results["metadatas"] else []
	matches = [
		{"source": m.get("source", "unknown") if m else "unknown", "text": d}
		for d, m in zip(docs, metas)
	]
	return json.dumps({"matches": matches})

def calculate_quote(unit_price_usd: float, quantity: int, discount_percent: float = 0.0) -> str:
	subtotal = unit_price_usd * quantity
	discount = subtotal * (discount_percent / 100)
	return json.dumps({
		"subtotal_usd": subtotal,
		"discount_usd": round(discount, 2),
		"final_total_usd": round(subtotal - discount, 2)
	})

AVAILABLE_TOOLS = {"search_sop": search_sop, "calculate_quote": calculate_quote}

TOOLS_SCHEMA = [
	{
		"type": "function",
		"function": {
			"name": "search_sop",
			"description": "Search company SOP and uploaded documents for rules, shipping, warranty/RMA, pricing, or discounts.",
			"parameters": {
				"type": "object",
				"properties": {"query": {"type": "string"}},
				"required": ["query"]
			}
		}
	},
	{
		"type": "function",
		"function": {
			"name": "calculate_quote",
			"description": "Calculate final order total in USD after bulk discount.",
			"parameters": {
				"type": "object",
				"properties": {
					"unit_price_usd": {"type": "number"},
					"quantity": {"type": "integer"},
					"discount_percent": {"type": "number"}
				},
				"required": ["unit_price_usd", "quantity"]
			}
		}
	}
]

# 4. FastAPI App & Schemas
app = FastAPI(title="Agentic RAG Operations API", version="2.0.0")

class AskRequest(BaseModel):
	question: str

class AskResponse(BaseModel):
	answer: str
	tools_used: list[str]
	sources: list[str]

@app.get("/health")
def health_check():
	return {"status": "ok", "indexed_docs": collection.count()}

@app.post("/ingest")
async def ingest_document(file: UploadFile = File(...)):
	filename = file.filename or "uploaded_file"
	ext = filename.lower().split(".")[-1]

	if ext not in {"pdf", "txt", "md"}:
		raise HTTPException(status_code=400, detail="Only .pdf, .txt, and .md files are supported.")

	raw_bytes = await file.read()

	if ext == "pdf":
		reader = PdfReader(io.BytesIO(raw_bytes))
		text = "\n".join(page.extract_text() or "" for page in reader.pages)
	else:
		text = raw_bytes.decode("utf-8", errors="ignore")

	chunks = chunk_text(text)
	if not chunks:
		raise HTTPException(status_code=400, detail="No readable text found in file.")

	ids = [f"{filename}_{uuid.uuid4().hex[:8]}_{i}" for i in range(len(chunks))]
	metadatas = [{"source": filename, "chunk": i} for i in range(len(chunks))]

	collection.upsert(ids=ids, documents=chunks, metadatas=metadatas)

	return {
		"status": "ingested",
		"filename": filename,
		"chunks_added": len(chunks),
		"total_docs": collection.count()
	}

@app.post("/ask", response_model=AskResponse)
def ask_agent(req: AskRequest):
	messages = [
		{
			"role": "system",
			"content": (
				"You are an Operations AI API. Always use search_sop for rules, policies, and prices, "
				"and calculate_quote for math. If the answer is not in the retrieved documents, say so clearly."
			)
		},
		{"role": "user", "content": req.question}
	]
	tools_used = []
	sources_used = []

	try:
		for _ in range(5):
			resp = client.chat.completions.create(
				model="gemini-3.5-flash-lite",
				messages=messages,
				tools=TOOLS_SCHEMA,
			)
			msg = resp.choices[0].message
			messages.append(msg)

			if not msg.tool_calls:
				return AskResponse(
					answer=msg.content,
					tools_used=tools_used,
					sources=list(dict.fromkeys(sources_used))
				)

			for tc in msg.tool_calls:
				fn_name = tc.function.name
				fn_args = json.loads(tc.function.arguments)
				tools_used.append(fn_name)
				result = AVAILABLE_TOOLS[fn_name](**fn_args)

				if fn_name == "search_sop":
					parsed = json.loads(result)
					for m in parsed.get("matches", []):
						if m.get("source"):
							sources_used.append(m["source"])

				messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

		return AskResponse(
			answer="Max reasoning steps reached.",
			tools_used=tools_used,
			sources=list(dict.fromkeys(sources_used))
		)
	except Exception as e:
		raise HTTPException(status_code=500, detail=str(e))

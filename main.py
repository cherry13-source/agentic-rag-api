import os
import json

import chromadb
from dotenv import load_dotenv
from fastapi import FastAPI
from openai import OpenAI
from pydantic import BaseModel

# 1. Load environment variables
load_dotenv(override=True)
client = OpenAI(
	base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
	api_key=os.getenv("GEMINI_API_KEY"),
)

# 2. Persistent ChromaDB (saves to ./chroma_db folder)
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="ops_sop")

# Seed SOP once if empty
if collection.count() == 0:
	collection.upsert(
		ids=["s1", "s2", "s3"],
		documents=[
			"Standard air freight from Hong Kong to Bengaluru takes 7 to 10 business days. Express courier takes 3 to 5 business days at a 35% premium.",
			"Every gaming peripheral has a 12-month warranty. RMA claims require an invoice number and a 15-second video showing the defect.",
			"Gaming mice are $22/unit and keyboards are $45/unit. Orders of 50+ units get a 15% bulk discount; 150+ units get 22% off plus free Bengaluru delivery.",
		],
	)


# 3. Tools
def search_sop(query: str) -> str:
	results = collection.query(query_texts=[query], n_results=2)
	return json.dumps({"matches": results["documents"][0]})


def calculate_quote(
	unit_price_usd: float, quantity: int, discount_percent: float = 0.0
) -> str:
	subtotal = unit_price_usd * quantity
	discount = subtotal * (discount_percent / 100)
	return json.dumps(
		{
			"subtotal_usd": subtotal,
			"discount_usd": round(discount, 2),
			"final_total_usd": round(subtotal - discount, 2),
		}
	)


AVAILABLE_TOOLS = {"search_sop": search_sop, "calculate_quote": calculate_quote}

TOOLS_SCHEMA = [
	{
		"type": "function",
		"function": {
			"name": "search_sop",
			"description": "Search company SOP for shipping, warranty/RMA, pricing, or discounts.",
			"parameters": {
				"type": "object",
				"properties": {"query": {"type": "string"}},
				"required": ["query"],
			},
		},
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
					"discount_percent": {"type": "number"},
				},
				"required": ["unit_price_usd", "quantity"],
			},
		},
	},
]

# 4. FastAPI App & Pydantic Schemas
app = FastAPI(title="Agentic RAG Operations API", version="1.0.0")


class AskRequest(BaseModel):
	question: str


class AskResponse(BaseModel):
	answer: str
	tools_used: list[str]


@app.get("/health")
def health_check():
	return {"status": "ok", "indexed_docs": collection.count()}


@app.post("/ask", response_model=AskResponse)
def ask_agent(req: AskRequest):
	messages = [
		{
			"role": "system",
			"content": "You are an Operations AI API. Always use search_sop for rules/prices and calculate_quote for math.",
		},
		{"role": "user", "content": req.question},
	]
	tools_used = []

	for _ in range(5):
		resp = client.chat.completions.create(
			model="gemini-3.5-flash-lite",
			messages=messages,
			tools=TOOLS_SCHEMA,
		)
		msg = resp.choices[0].message
		messages.append(msg)

		if not msg.tool_calls:
			return AskResponse(answer=msg.content, tools_used=tools_used)

		for tc in msg.tool_calls:
			fn_name = tc.function.name
			fn_args = json.loads(tc.function.arguments)
			tools_used.append(fn_name)
			result = AVAILABLE_TOOLS[fn_name](**fn_args)
			messages.append(
				{"role": "tool", "tool_call_id": tc.id, "content": result}
			)

	return AskResponse(answer="Max reasoning steps reached.", tools_used=tools_used)

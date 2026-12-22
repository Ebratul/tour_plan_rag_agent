# TourPlan BD — RAG agent

The travel assistant behind the TourPlan BD chatbot. It is a FastAPI service with a **LangGraph** agent that answers from real data. It uses **LangChain** tools that call the [backend](https://github.com/Ebratul/tour_plan_backend), plus a **pgvector** knowledge index. **LangSmith** tracing is optional.

```
frontend ──► backend /api/v1/chatbot/message ──► rag_agent /chat
                                                   ├─ LangGraph agent (OpenAI compatible LLM, e.g. OpenRouter free models)
                                                   ├─ tools → backend public API (hotels, rooms, buses, seats, today's food, shops, planner)
                                                   ├─ propose tools → backend /chat-actions/propose (traveller confirms)
                                                   └─ search_knowledge → pgvector (fastembed or API embeddings)
```

## Everything is controlled from the admin panel
`GET /api/v1/internal/ai-config` on the backend provides the following. They are cached for 30 s, so changes apply without a restart.

| Setting | Default |
|---|---|
| API base URL | `https://openrouter.ai/api/v1` |
| API key | empty (the assistant replies "not configured" until it is set) |
| Chat model | `meta-llama/llama-3.3-70b-instruct:free` |
| Temperature, max output tokens, max input characters, memory size | 0.3, 1024, 4000, 10 |
| System prompt | travel assistant rules |
| Embedding provider | `local` (fastembed, free, CPU) or `openai_compatible` |
| Embedding model | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (handles Bangla) |
| Chunk size / overlap / top k | 800 / 120 / 4 |
| LangSmith tracing, key, project | off |

Changing the embedding model or the chunk size needs **Admin › AI assistant › Rebuild knowledge**, which calls `POST /ingest`. Each embedding model gets its own collection, so vector sizes never mix.

## Endpoints (all need the `x-internal-key` header except `/health`)
| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | status, model, embedding, configured |
| POST | `/chat` | `{ message, session_id, locale, user }` → `{ reply, cards[], sessionId }` |
| POST | `/ingest` | rebuild the knowledge index from backend content and admin knowledge docs |
| POST | `/retrieve` | debug search over the index |

The agent never books or pays by itself. It returns link cards (hotel, bus, food, shop, plan), and for bookings it calls `propose_bus_booking`, `propose_hotel_booking` or `propose_trip_plan`. These create a pending request on the backend and return an **action card**; nothing happens until the traveller presses **Confirm** in the chat. The user id comes from the server request, never from the model, and a logged-out traveller is asked to log in. Errors are sent to the backend Log table, so they appear on **Admin › Logs**. If a model has no tool calling, the agent falls back to plain RAG.

## Run
```bash
cp .env.example .env    # BACKEND_URL, INTERNAL_API_KEY (same as backend), DATABASE_URL (pgvector)
uv sync
uv run uvicorn app.main:app --reload --port 8000
uv run pytest           # set TEST_USER_ID to a real user id to also run the proposal test
```
The first ingest downloads the fastembed model (about 220 MB) into `local_cache/`.

import os
import json
import math
import tempfile
from flask import Flask, session, redirect, url_for, request, render_template, jsonify
from google_auth_oauthlib.flow import Flow
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
import io
import openai
import numpy as np
import faiss
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("Set OPENAI_API_KEY in environment")
openai.api_key = OPENAI_API_KEY

GOOGLE_CLIENT_SECRETS_FILE = "client_secrets.json"
SCOPES = ["https://www.googleapis.com/auth/drive.readonly","openid","https://www.googleapis.com/auth/userinfo.email","https://www.googleapis.com/auth/userinfo.profile"]

app = Flask(_name_)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-change-me")

# In-memory RAG store per session (for demo). In production use a persistent DB.
# We'll keep: index, vectors_metadata (list of dicts), doc_texts
# Structure stored in session_storage dict keyed by session_id (session['id'])
session_storage = {}

EMBED_DIM = 1536  # OpenAI text-embedding-3-small default dims (if using text-embedding-3-large check dims)
TOP_K = 4
SIMILARITY_THRESHOLD = 0.75  # cosine similarity threshold to decide "found in docs"

def make_flow():
    return Flow.from_client_secrets_file(
        GOOGLE_CLIENT_SECRETS_FILE,
        scopes=SCOPES,
        redirect_uri=url_for('oauth2callback', _external=True)
    )

def get_credentials_from_session():
    token = session.get("credentials")
    if not token:
        return None
    creds = Credentials(
        token=token["token"],
        refresh_token=token.get("refresh_token"),
        token_uri=token.get("token_uri"),
        client_id=token.get("client_id"),
        client_secret=token.get("client_secret"),
        scopes=token.get("scopes"),
    )
    return creds

# --- Embedding & FAISS helpers ---
def openai_embed(text):
    # Use OpenAI embeddings API
    resp = openai.Embedding.create(model="text-embedding-3-small", input=text)
    return np.array(resp["data"][0]["embedding"], dtype=np.float32)

def normalize(vecs):
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms==0] = 1.0
    return vecs / norms

def create_faiss_index(dim):
    index = faiss.IndexFlatIP(dim)  # inner product on normalized vectors => cosine
    return index

def cosine_similarity(vecA, vecB):
    # both 1D numpy arrays
    denom = (np.linalg.norm(vecA) * np.linalg.norm(vecB))
    if denom == 0:
        return 0.0
    return float(np.dot(vecA, vecB) / denom)

def ensure_session_store():
    sid = session.get("sid")
    if not sid:
        sid = os.urandom(16).hex()
        session["sid"] = sid
    if sid not in session_storage:
        # init per-session store
        session_storage[sid] = {
            "index": None,
            "metadatas": [],  # list of dicts: {doc_id, doc_title, chunk_text}
            "embeddings": None  # numpy array of stored vectors (normalized)
        }
    return session_storage[sid]

# --- Routes ---
@app.route("/")
def index():
    creds = get_credentials_from_session()
    logged_in = creds is not None
    return render_template("index.html", logged_in=logged_in)

@app.route("/login")
def login():
    flow = make_flow()
    authorization_url, state = flow.authorization_url(access_type="offline", include_granted_scopes="true", prompt="consent")
    session["oauth_state"] = state
    return redirect(authorization_url)

@app.route("/logout")
def logout():
    session_keys = list(session.keys())
    for k in session_keys:
        session.pop(k, None)
    return redirect(url_for("index"))

@app.route("/oauth2callback")
def oauth2callback():
    state = session.get("oauth_state", None)
    flow = make_flow()
    flow.fetch_token(authorization_response=request.url)
    creds = flow.credentials
    # store necessary credentials in session (do not store secret in production)
    session["credentials"] = {
        "token": creds.token,
        "refresh_token": creds.refresh_token,
        "token_uri": creds.token_uri,
        "client_id": creds.client_id,
        "client_secret": creds.client_secret,
        "scopes": creds.scopes
    }
    return redirect(url_for("index"))

@app.route("/list_docs")
def list_docs():
    creds = get_credentials_from_session()
    if not creds:
        return jsonify({"error":"not_authenticated"}), 401
    drive = build("drive", "v3", credentials=creds)
    # list google docs in user's drive
    q = "mimeType='application/vnd.google-apps.document' and trashed=false"
    results = drive.files().list(q=q, fields="files(id,name,modifiedTime,owners)").execute()
    files = results.get("files", [])
    simplified = [{"id": f["id"], "name": f["name"]} for f in files]
    return jsonify({"files": simplified})

@app.route("/add_docs", methods=["POST"])
def add_docs():
    creds = get_credentials_from_session()
    if not creds:
        return jsonify({"error":"not_authenticated"}), 401
    data = request.json
    doc_ids = data.get("doc_ids", [])
    if not doc_ids:
        return jsonify({"error":"no_docs_selected"}), 400
    drive = build("drive", "v3", credentials=creds)

    store = ensure_session_store()
    if store["index"] is None:
        store["index"] = create_faiss_index(EMBED_DIM)
        store["metadatas"] = []
        store["embeddings"] = np.empty((0, EMBED_DIM), dtype=np.float32)

    for doc_id in doc_ids:
        try:
            # Export Google Doc as plain text
            request_media = drive.files().export_media(fileId=doc_id, mimeType="text/plain")
            fh = io.BytesIO()
            downloader = MediaIoBaseDownload(fh, request_media)
            done = False
            while not done:
                status, done = downloader.next_chunk()
            fh.seek(0)
            text = fh.read().decode("utf-8")
            # chunk text into reasonably sized pieces
            chunks = chunk_text(text, max_chars=1000)
            for chunk in chunks:
                emb = openai_embed(chunk)
                # normalize
                emb_norm = emb / (np.linalg.norm(emb)+1e-12)
                # add to index
                store["index"].add(np.expand_dims(emb_norm, axis=0))
                store["metadatas"].append({
                    "doc_id": doc_id,
                    "doc_title": "Google Doc",
                    "chunk_text": chunk
                })
                store["embeddings"] = np.vstack([store["embeddings"], emb_norm.reshape(1, -1)])
        except Exception as e:
            print("Error fetching doc:", e)
            continue
    return jsonify({"status":"added", "num_chunks": len(store["metadatas"])})

@app.route("/query", methods=["POST"])
def query():
    creds = get_credentials_from_session()
    if not creds:
        return jsonify({"error":"not_authenticated"}), 401
    q = request.json.get("question", "")
    if not q:
        return jsonify({"error":"empty_question"}), 400

    store = ensure_session_store()
    found_in_docs = False
    retrieved_texts = []

    if store["index"] is not None and len(store["metadatas"])>0:
        q_emb = openai_embed(q)
        q_emb_norm = q_emb / (np.linalg.norm(q_emb)+1e-12)
        # search
        D, I = store["index"].search(np.expand_dims(q_emb_norm, axis=0), TOP_K)
        # D are inner products since we used IndexFlatIP on normalized vectors -> cosine similarities
        sims = D[0].tolist()
        ids = I[0].tolist()
        for sim, idx in zip(sims, ids):
            if idx < 0 or idx >= len(store["metadatas"]):
                continue
            if sim >= SIMILARITY_THRESHOLD:
                found_in_docs = True
            retrieved_texts.append({"score": float(sim), "text": store["metadatas"][idx]["chunk_text"]})
    # Build prompt
    system_prompt = "You are a helpful assistant. Use the provided document context to answer. If context doesn't contain the answer, explicitly say 'Answer not found in user documents.' then provide a general answer."
    if found_in_docs and retrieved_texts:
        # join top retrieved texts
        combined_context = "\n\n---\n\n".join([r["text"] for r in retrieved_texts])
        user_prompt = f"Context:\n{combined_context}\n\nQuestion: {q}\nProvide a concise, relevant answer and cite 'source: user_doc' if answer used user doc content."
    else:
        user_prompt = f"Answer not found in user documents.\n\nQuestion: {q}\nPlease provide a helpful answer from general knowledge."

    # call OpenAI ChatCompletion (gpt-4o or gpt-3.5-turbo depending on key access)
    resp = openai.ChatCompletion.create(
        model="gpt-4o-mini",
        messages=[
            {"role":"system", "content": system_prompt},
            {"role":"user", "content": user_prompt}
        ],
        max_tokens=500,
        temperature=0.2
    )
    chat_text = resp["choices"][0]["message"]["content"]
    return jsonify({
        "answer": chat_text,
        "found_in_docs": found_in_docs,
        "retrieved": retrieved_texts
    })

# --- Utility: simple chunker ---
def chunk_text(text, max_chars=1000, overlap=200):
    if not text:
        return []
    text = text.replace("\r\n", "\n")
    chunks = []
    start = 0
    L = len(text)
    while start < L:
        end = start + max_chars
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start = end - overlap
        if start < 0:
            start = 0
    return chunks

if _name_ == "_main_":
    app.run(debug=True, port=5000)
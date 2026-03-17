"""
Quick smoke-test for the AI Document Intelligence API.
Run AFTER starting the server: python app.py

Usage:
    python test_api.py
"""

import os
import sys
import json
import requests

BASE_URL = os.getenv("API_URL", "http://localhost:8000")


def check(label: str, condition: bool):
    icon = "PASS" if condition else "FAIL"
    print(f"  [{icon}]  {label}")
    if not condition:
        sys.exit(1)


def main():
    print("\n=== AI Document Intelligence — API Test ===\n")

    # 1. Health check
    print("1. Health check")
    r = requests.get(f"{BASE_URL}/health", timeout=10)
    check("status 200", r.status_code == 200)
    body = r.json()
    check("status is ok", body["status"] == "ok")
    print(f"     index_loaded={body['index_loaded']}, "
          f"total_vectors={body['total_vectors']}\n")

    # 2. Ingest a sample document
    print("2. Ingest sample document")
    sample_text = (
        "Distributed systems are networks of computers that work together "
        "to appear as a single system. Key challenges include consistency, "
        "availability, and partition tolerance (CAP theorem). "
        "Common patterns include microservices, event sourcing, and CQRS. "
        "Fault tolerance is achieved through replication and leader election. "
        "FAISS enables fast approximate nearest-neighbour search over dense vectors."
    )
    sample_path = "/tmp/sample_doc.txt"
    with open(sample_path, "w") as f:
        f.write(sample_text)

    with open(sample_path, "rb") as f:
        r = requests.post(
            f"{BASE_URL}/ingest",
            files={"file": ("sample_doc.txt", f, "text/plain")},
            timeout=60,
        )
    check("ingest status 200", r.status_code == 200)
    body = r.json()
    check("chunks created > 0", body["chunks_created"] > 0)
    print(f"     chunks_created={body['chunks_created']}, "
          f"index_size={body['index_size']}\n")

    # 3. Semantic search via GET
    print("3. Semantic search (GET /search)")
    r = requests.get(
        f"{BASE_URL}/search",
        params={"q": "what is fault tolerance?", "top_k": 3},
        timeout=30,
    )
    check("search status 200", r.status_code == 200)
    body = r.json()
    check("source chunks returned", len(body["source_chunks"]) > 0)
    check("retrieval time measured", body["retrieval_time_ms"] > 0)
    print(f"     retrieval_time_ms={body['retrieval_time_ms']}")
    print(f"     top chunk: {body['source_chunks'][0][:80]}...\n")

    # 4. QA query via POST
    print("4. QA query (POST /query)")
    r = requests.post(
        f"{BASE_URL}/query",
        json={"query": "What is the CAP theorem?", "top_k": 3},
        timeout=60,
    )
    check("query status 200", r.status_code == 200)
    body = r.json()
    check("answer returned", len(body["answer"]) > 0)
    print(f"     answer: {body['answer'][:120]}\n")

    # 5. Clear index
    print("5. Clear index (DELETE /index)")
    r = requests.delete(f"{BASE_URL}/index", timeout=10)
    check("clear status 200", r.status_code == 200)

    r = requests.get(f"{BASE_URL}/health", timeout=10)
    body = r.json()
    check("index cleared (0 vectors)", body["total_vectors"] == 0)
    print()

    print("=== All tests passed ===\n")


if __name__ == "__main__":
    main()

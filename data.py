import os

server_docs = {
    1: [
        "Breaking news: AI models now generate human-level text.",
        "Government announces new cybersecurity policies.",
        "Economic growth driven by technology innovation.",
        "Elections spark debates about digital privacy and data use."
    ],
    2: [
        "Quantum computing research explores new qubit architectures.",
        "Neural networks improve protein folding predictions.",
        "Deep reinforcement learning optimizes robot motion control.",
        "Graph-based models enhance recommendation systems."
    ],
    3: [
        "Python is a popular programming language for AI and ML.",
        "Kubernetes simplifies container orchestration in cloud systems.",
        "Distributed databases improve data consistency and scalability.",
        "GPU clusters accelerate model training and inference."
    ]
}

# Directory to save files
os.makedirs("server_docs", exist_ok=True)

# Save each server's docs in a separate file
for rank, docs in server_docs.items():
    file_path = f"server_docs/server_{rank}_docs.txt"
    with open(file_path, "w", encoding="utf-8") as f:
        for doc in docs:
            f.write(doc + "\n")
    print(f"Saved server {rank} documents to {file_path}")

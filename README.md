# Mwanedu Chatbot

**Mwanedu** is a Retrieval-Based Chatbot designed to provide offline, region-specific agricultural guidance to farmers. It helps answer questions about crop diseases, pest management, fertilizer use, and other farming best practices.

---

## Features

- Fully **offline capable** using local embeddings and FAISS index.
- **Region-, crop-, and growth stage-specific** recommendations.
- Optional **small T5 model** for making responses more readable.
- Easy **knowledge base updates**: simply add new guides and rebuild embeddings.
- Lightweight and optimized for **low-end devices** in rural areas.

---

## Folder Structure
MwaneduChatbotModel/
│
├── README.md
├── requirements.txt
├── config.py
├── run_chatbot.py
├── data/
│ ├── raw/ # Original PDF, CSV, TXT files
│ ├── processed/ # knowledge_base.json
│ └── embeddings/ # kb_embeddings.npy, faiss_index.bin
├── src/
│ ├── init.py
│ ├── preprocess.py
│ ├── kb_builder.py
│ ├── retriever.py
│ ├── metadata_filter.py
│ ├── response_generator.py
│ └── utils.py
├── models/
│ ├── sentence_embedding/
│ │ └── all-MiniLM-L6-v2/
│ └── t5_flan_small/ # Optional
└── logs/ 
  └── chatbot_logs.log

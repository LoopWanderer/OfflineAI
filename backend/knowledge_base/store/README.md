# store/

Runtime-only Knowledge Base data: the FAISS index, its JSON metadata
sidecar, and the original files the user has added. Wiped by
`lifecycle.py` on every server start AND stop (Task 0.9) -- nothing here
is meant to persist, and nothing is committed here beyond this note.

# store/

Runtime-only Knowledge Base data, created at runtime and laid out as:

```
index/kb.faiss        the FAISS vector index
index/kb_meta.json    per-chunk metadata sidecar (doc id, source file,
                      chunk text, media type, timestamps)
index/kb_docs.json    per-document manifest (original file registry)
index/kb_siglip.* / kb_colqwen.*   the optional visual packs' indexes
originals/<doc_id>/   the original files the user has added, plus a
                      video's keyframes/ and (ColQwen pack only) a PDF's pages/
```

Everything above is wiped by `lifecycle.py` on every server start AND stop
(Task 0.9) -- nothing here is meant to persist across a restart. This
`README.md` is the only tracked file (the wipe preserves it); everything
else is gitignored. Conversation text is never written here.

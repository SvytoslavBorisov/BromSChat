from pathlib import Path
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocIngestService:
    def __init__(self, base_dir, embeddings):
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.embeddings = embeddings

    def _index_dir(self, user_id):
        folder = self.base_dir / str(user_id)
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _index_paths(self, user_id):
        return self._index_dir(user_id)

    def _load_store(self, user_id):
        folder = self._index_paths(user_id)
        faiss_path = folder / "index.faiss"
        if not faiss_path.exists():
            return None
        return FAISS.load_local(folder_path=str(folder), embeddings=self.embeddings, allow_dangerous_deserialization=True)

    def _save_store(self, store, user_id):
        folder = self._index_paths(user_id)
        store.save_local(folder_path=str(folder))

    def ingest_file(self, user_id, file_path: Path, *, chunk_size=800, chunk_overlap=120):
        ext = file_path.suffix.lower()
        if ext in (".txt", ".md"):
            loader = TextLoader(str(file_path), encoding="utf-8")
        elif ext == ".pdf":
            loader = PyPDFLoader(str(file_path))
        elif ext == ".docx":
            loader = Docx2txtLoader(str(file_path))
        else:
            raise ValueError("ý?‘??ø‘' ?ç õ???ç‘?ø?. ?‘?õ?>‘?ú‘?ü‘'ç txt, md, pdf ñ>ñ docx.")
        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        chunks = splitter.split_documents(docs)
        for i, ch in enumerate(chunks):
            ch.metadata = {"source": file_path.name, "chunk_id": f"{file_path.name}-{i}"}
        store = self._load_store(user_id)
        if store is None:
            store = FAISS.from_documents(chunks, self.embeddings)
        else:
            new_store = FAISS.from_documents(chunks, self.embeddings)
            store.merge_from(new_store)
        self._save_store(store, user_id)
        return {"chunks": len(chunks)}

    def answer(self, user_id, query, llm, *, top_k=4):
        store = self._load_store(user_id)
        if store is None:
            return None
        docs = store.similarity_search(query, k=top_k)
        context_lines = []
        sources = []
        for d in docs:
            cid = d.metadata.get("chunk_id") or "chunk"
            src = d.metadata.get("source") or "source"
            context_lines.append(f"[{cid}] {d.page_content}")
            sources.append({"source": src, "chunk_id": cid})
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "÷‘< ?‘'?ç‘Øøç‘?‘? ?ø ??õ‘??‘? õ? úø?‘?‘?ç??‘<? ??ó‘??ç?‘'ø?. ?‘?õ?>‘?ú‘?ü ‘'?>‘?ó? õ‘?ç??‘?‘'ø?>ç??‘<ü ó??‘'çó‘?‘' ñ ‘?‘?‘<>øü‘?‘? ?ø chunk_id ? ó?ø?‘?ø‘'?‘<‘: ‘?ó?+óø‘:.",
                ),
                (
                    "human",
                    "'?õ‘??‘?: {question}\n???‘'çó‘?‘':\n{context}\n?‘'?ç‘'‘? ó‘?ø‘'ó? õ?-‘?‘?‘?‘?óñ, ‘?óøñ chunk_id ? ó??‘Åç õ‘?ç?>?ç?ñü, ç‘?>ñ ñ‘?õ?>‘?ú‘?ç‘?‘? ‘\"øó‘'.",
                ),
            ]
        )
        formatted = prompt.format_prompt(question=query, context="\n".join(context_lines))
        answer = llm.invoke(formatted.to_messages())
        text = answer.content if hasattr(answer, "content") else str(answer)
        return {"answer": text, "sources": sources}

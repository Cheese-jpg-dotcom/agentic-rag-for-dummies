import os
import config
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore, FastEmbedSparse, RetrievalMode
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels


def _repo_dir(model_id: str, cache_root: str) -> str:
    """HF-style cache folder name for a repo id, e.g. Qwen/Qwen3-Embedding-0.6B."""
    return os.path.join(cache_root, "models--" + model_id.replace("/", "--"))


def _snapshot_has_weights(repo_dir: str, required: tuple[str, ...]) -> bool:
    """True if any snapshot under repo_dir contains all required files."""
    snapshots = os.path.join(repo_dir, "snapshots")
    if not os.path.isdir(snapshots):
        return False
    for revision in os.listdir(snapshots):
        snapshot = os.path.join(snapshots, revision)
        if not os.path.isdir(snapshot):
            continue
        if all(os.path.isfile(os.path.join(snapshot, name)) for name in required):
            return True
    return False


class VectorDbManager:
    __client: QdrantClient
    __dense_embeddings: HuggingFaceEmbeddings
    __sparse_embeddings: FastEmbedSparse
    def __init__(self):
        self.__client = QdrantClient(path=config.QDRANT_DB_PATH)

        # Dense: use cached weights offline when present; otherwise download once.
        dense_repo = _repo_dir(config.DENSE_MODEL, config.HF_HUB_CACHE)
        dense_cached = _snapshot_has_weights(
            dense_repo, ("config.json", "model.safetensors")
        ) or _snapshot_has_weights(dense_repo, ("config.json", "pytorch_model.bin"))
        if dense_cached:
            print(f"✓ Dense model '{config.DENSE_MODEL}' found in local cache — loading offline.")
        elif config.MODEL_OFFLINE:
            raise RuntimeError(
                f"MODEL_OFFLINE=true but '{config.DENSE_MODEL}' is not cached in "
                f"{config.HF_HUB_CACHE}. Download it once with MODEL_OFFLINE=false."
            )
        else:
            print(f"↓ Dense model '{config.DENSE_MODEL}' not cached — downloading once to {config.HF_HUB_CACHE}.")
        self.__dense_embeddings = HuggingFaceEmbeddings(
            model_name=config.DENSE_MODEL,
            cache_folder=config.HF_HUB_CACHE,
            model_kwargs={"local_files_only": dense_cached or config.MODEL_OFFLINE},
        )

        # Sparse: use cached weights offline when present; otherwise download once.
        sparse_repo = _repo_dir(config.SPARSE_MODEL, config.FASTEMBED_CACHE_DIR)
        sparse_cached = _snapshot_has_weights(sparse_repo, ())
        if sparse_cached:
            print(f"✓ Sparse model '{config.SPARSE_MODEL}' found in local cache — loading offline.")
        elif config.MODEL_OFFLINE:
            raise RuntimeError(
                f"MODEL_OFFLINE=true but '{config.SPARSE_MODEL}' is not cached in "
                f"{config.FASTEMBED_CACHE_DIR}. Download it once with MODEL_OFFLINE=false."
            )
        else:
            print(f"↓ Sparse model '{config.SPARSE_MODEL}' not cached — downloading once to {config.FASTEMBED_CACHE_DIR}.")
        self.__sparse_embeddings = FastEmbedSparse(
            model_name=config.SPARSE_MODEL,
            cache_dir=config.FASTEMBED_CACHE_DIR,
            local_files_only=sparse_cached or config.MODEL_OFFLINE,
        )

    def _dense_vector_size(self):
        return len(self.__dense_embeddings.embed_query("test"))

    @staticmethod
    def _collection_vector_size(collection_info):
        vectors_config = collection_info.config.params.vectors
        if hasattr(vectors_config, "size"):
            return vectors_config.size
        if isinstance(vectors_config, dict) and vectors_config:
            first_vector = next(iter(vectors_config.values()))
            return getattr(first_vector, "size", None)
        return None

    def create_collection(self, collection_name):
        expected_size = self._dense_vector_size()
        if not self.__client.collection_exists(collection_name):
            print(f"Creating collection: {collection_name}...")
            self.__client.create_collection(
                collection_name=collection_name,
                vectors_config=qmodels.VectorParams(size=expected_size, distance=qmodels.Distance.COSINE),
                sparse_vectors_config={config.SPARSE_VECTOR_NAME: qmodels.SparseVectorParams()},
            )
            print(f"✓ Collection created: {collection_name}")
        else:
            collection_info = self.__client.get_collection(collection_name)
            existing_size = self._collection_vector_size(collection_info)
            if existing_size and existing_size != expected_size:
                raise ValueError(
                    f"Qdrant collection '{collection_name}' has dense vector size "
                    f"{existing_size}, but '{config.DENSE_MODEL}' produces size "
                    f"{expected_size}. Clear and re-index the collection after "
                    "changing embedding models."
                )
            print(f"✓ Collection already exists: {collection_name}")

    def delete_collection(self, collection_name):
        try:
            if self.__client.collection_exists(collection_name):
                print(f"Removing existing Qdrant collection: {collection_name}")
                self.__client.delete_collection(collection_name)
        except Exception as e:
            raise RuntimeError(f"Unable to delete Qdrant collection '{collection_name}'.") from e

    def get_collection(self, collection_name) -> QdrantVectorStore:
        try:
            return QdrantVectorStore(
                    client=self.__client,
                    collection_name=collection_name,
                    embedding=self.__dense_embeddings,
                    sparse_embedding=self.__sparse_embeddings,
                    retrieval_mode=RetrievalMode.HYBRID,
                    sparse_vector_name=config.SPARSE_VECTOR_NAME
                )
        except Exception as e:
            raise RuntimeError(f"Unable to initialize Qdrant collection '{collection_name}'.") from e

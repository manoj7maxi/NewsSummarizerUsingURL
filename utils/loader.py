from langchain_community.document_loaders import UnstructuredURLLoader

def load_articles(urls: list[str]):
    loader = UnstructuredURLLoader(
        urls=urls,
        headers={"User-Agent": "Mozilla/5.0"}
    )
    return loader.load()
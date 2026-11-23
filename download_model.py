import os
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"   # plus patient sur connexion lente

from huggingface_hub import snapshot_download

path = snapshot_download("intfloat/multilingual-e5-small")
print("Téléchargé dans :", path)
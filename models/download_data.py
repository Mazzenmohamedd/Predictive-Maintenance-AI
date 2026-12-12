from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="SoyVitou/NASA-C-MAPSS-Turbofan-Engine",
    repo_type="dataset",
    allow_patterns="processed/*",
    local_dir="data"
)

print("Download completed!")
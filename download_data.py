from huggingface_hub import snapshot_download
import config

# downloads data/processed/FD00X/{train,test}.parquet into the project folder
snapshot_download(
    repo_id="SoyVitou/NASA-C-MAPSS-Turbofan-Engine",
    repo_type="dataset",
    allow_patterns="processed/*",
    local_dir=config.BASE_DIR / "data",
)

print("Download completed!")

import polars as pl

def peek():
    url = "hf://datasets/ai4bharat/MSMARCO-XI/train/hintrain.parquet"
    print(f"Scanning {url}...")
    df = pl.scan_parquet(url)
    print("Schema:", df.schema)
    print("Head:")
    print(df.head(2).collect())

if __name__ == "__main__":
    peek()

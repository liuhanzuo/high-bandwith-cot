"""Recreate the original prepared files from pinned public dataset/model snapshots."""
import argparse,json,sys
from pathlib import Path
from huggingface_hub import hf_hub_download,snapshot_download

HERE=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data-root",required=True)
    parser.add_argument("--model",required=True)
    args=parser.parse_args()
    root=Path(args.data_root).resolve();model=Path(args.model).resolve()
    root.mkdir(parents=True,exist_ok=True)
    expected=json.loads((HERE/"provenance/data-manifest.json").read_text())
    snapshot_download("Qwen/Qwen2.5-Math-1.5B-Instruct",revision=expected["model_revision"],
        local_dir=model,allow_patterns=["*.json","*.safetensors","tokenizer*","vocab.json","merges.txt"])
    gsm_revision=(HERE/"provenance/dataset-cache/gsm8k/main/train-00000-of-00001.parquet.metadata").read_text().splitlines()[0]
    meta_cache=list((HERE/"provenance/dataset-cache/metamath").rglob("*.metadata"))
    assert len(meta_cache)==1
    meta_revision=meta_cache[0].read_text().splitlines()[0]
    meta_name=meta_cache[0].name.removesuffix(".metadata")
    gsm=[hf_hub_download("openai/gsm8k",f"main/{split}-00000-of-00001.parquet",
          repo_type="dataset",revision=gsm_revision,local_dir=root/"raw/gsm8k")
         for split in ["train","test"]]
    meta=hf_hub_download("meta-math/MetaMathQA",meta_name,repo_type="dataset",
                         revision=meta_revision,local_dir=root/"raw/metamath")
    (root/"assets.json").write_text(json.dumps(dict(model_revision=expected["model_revision"],
                                                  gsm8k=gsm,metamath=meta),indent=2)+"\n")
    sys.path.insert(0,str(HERE/"code"))
    from scripts import small_b_prepare
    small_b_prepare.ROOT=root
    small_b_prepare.MODEL=str(model)
    small_b_prepare.main()
    actual=json.loads((root/"prepared/manifest.json").read_text())
    assert actual["hashes"]==expected["hashes"],"Prepared file hashes differ from the original run"
    print("PASS: all prepared file hashes match the original experiment")
if __name__=="__main__":main()

"""Print a fresh SFT/RL command from recorded arguments. Does not launch any job."""
import argparse,json,shlex,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",choices=["sft","rl"],required=True)
    parser.add_argument("--arm",choices=list("ABCDEFG")+["B-SCR","G-SCR"],required=True)
    parser.add_argument("--data-root",required=True,help="Directory containing prepared/")
    parser.add_argument("--model",required=True)
    parser.add_argument("--sft-root",required=True,help="Directory with matching <group>-seed0 SFT runs")
    parser.add_argument("--output-root",required=True,help="Fresh result directory root")
    args=parser.parse_args()
    group=args.arm.split("-")[0]
    if args.stage=="sft":
        actual=json.loads((HERE/"raw/sft"/group/"config.json").read_text())
        output=Path(args.sft_root)/f"{group}-seed0"
        actual.update(model=args.model,output=str(output))
        actual.pop("shared_gpu",None)
        script="small_b_train.py"
    else:
        actual=json.loads((HERE/"raw"/args.arm/"report.json").read_text())["args"].copy()
        output=Path(args.output_root)/(args.arm+"-seed0")
        actual.update(model=args.model,init_dir=str(Path(args.sft_root)/f"{group}-seed0"/"checkpoint-01250"),
                      output_dir=str(output),resume=None)
        script="small_b_scr.py" if args.arm.endswith("SCR") else "small_b_rl.py"
        for key in ["method","arm"]:actual.pop(key,None)
    if output.exists():raise FileExistsError(f"Use a fresh output directory: {output}")
    prepared=Path(args.data_root)/"prepared"
    actual.update(train=str(prepared/("sft.jsonl" if args.stage=="sft" else "rl.jsonl")),
                  dev=str(prepared/"dev.jsonl"),test=str(prepared/"test.jsonl"))
    command=[sys.executable,"-B",str(HERE/"code/scripts"/script)]
    for key,value in actual.items():
        if value is None or value is False:continue
        command.append("--"+key.replace("_","-"))
        if value is not True:command.append(str(value))
    print(shlex.join(command))
if __name__=="__main__":main()

import subprocess
import os

path = os.path.abspath(os.path.dirname(__file__)) 
target_script_path = path + "ModelProfiler.py"


def run_nsys_trace( output_path):
    # 构造 nsys 命令
    cmd = [
        "nsys", "profile",
        "--trace=cuda,nvtx,osrt",
        "--force-overwrite=true",
        "--output", output_path,
        "python", target_script_path
    ]

    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def export_to_json(qdrep_file, output_json="trace.json"):
    cmd = [
        "nsys", "export",
        "--type", "json",
        "--output", output_json,
        qdrep_file
    ]
    print("Exporting to JSON:", " ".join(cmd))
    subprocess.run(cmd, check=True)
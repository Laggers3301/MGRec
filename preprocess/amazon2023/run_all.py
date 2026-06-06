import os
import subprocess

def run_script(script_name):
    print(f"\n{'='*50}")
    print(f" 开始执行: {script_name}")
    print(f"{'='*50}")
    result = subprocess.run(["python", script_name])
    if result.returncode != 0:
        print(f"\n❌ {script_name} 执行失败，中断管线。")
        exit(1)
    print(f"\n✅ {script_name} 执行成功！\n")

if __name__ == "__main__":
    # 确保在当前目录下执行
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(cur_dir)

    scripts = [
        "step1_parse_raw.py",
        "step2_kcore_filter.py",
        "step3_cold_start_analysis.py",
        "step4_split_dataset.py",
        "step5_extract_features.py"
    ]
    
    for script in scripts:
        run_script(script)
        
    print("🎉 全部预处理流程执行完毕！")
    print("您可以前往 ../../data/ 对应目录查看最终生成的 JSON 及 NPY 文件。")

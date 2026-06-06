import json
import os
import requests
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
from config import Config

def download_image(url, save_path):
    if os.path.exists(save_path):
        return True
    try:
        # 设置超时，防止卡死
        response = requests.get(url, timeout=10, stream=True)
        if response.status_code == 200:
            with open(save_path, 'wb') as f:
                for chunk in response.iter_content(1024):
                    f.write(chunk)
            return True
        return False
    except Exception as e:
        return False

def main():
    urls_path = os.path.join(Config.OUTPUT_DIR, "image_urls.json")
    if not os.path.exists(urls_path):
        print(f"缺失 {urls_path}，请先运行 step5。")
        return
        
    with open(urls_path, "r") as f:
        image_urls = json.load(f)
        
    print(f"共发现 {len(image_urls)} 个商品条目...")
    
    img_dir = os.path.join(Config.OUTPUT_DIR, "images")
    os.makedirs(img_dir, exist_ok=True)
    
    # 构建任务列表
    tasks = []
    for int_id, url in enumerate(image_urls):
        if url: # 有些可能是空字符串
            # 只用 int_id 命名，方便以后通过 int_id 直接拿图
            save_path = os.path.join(img_dir, f"{int_id}.jpg") 
            tasks.append((url, save_path))
            
    print(f"共有 {len(tasks)} 张图片需要下载。")
    
    success_count = 0
    
    # 鉴于图片可能很多，开启多线程下载
    max_workers = 16 
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(download_image, url, path) for url, path in tasks]
        for future in tqdm(futures, total=len(tasks), desc="下载图片"):
            if future.result():
                success_count += 1
                
    print(f"\n图片下载完成！成功 {success_count}/{len(tasks)}。")
    print(f"图片保存在: {img_dir}")
    print("您可以基于这些真实图片生成视觉特征 (如 SigLIP-SO400M)！")

if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
import json, os, subprocess, zipfile, io, shutil
OUT = r"D:/ai-tools/github"
REPOS = [
 "yancyfeng999-star/cross-border-ecommerce-scraper",
 "nerufuyo/neru-scrapper",
 "paulodaroda/shopee-scraper".replace("paulodaroda","paulodarosa"),
 "DAILtech/PriceDive",
 "TimsPizza/FlowExcel",
 "Sudhanshu1304/table-transformer",
 "TobiasLau-Lab/cross-border-ecommerce-skills",
 "PabloAlaniz/MercadoLibre-Scraper",
]
def curl_json(url):
    r = subprocess.run(["curl","-s","-m","25",url], capture_output=True)
    try: return json.loads(r.stdout)
    except: return {}
for repo in REPOS:
    name = repo.split("/")[1]
    dest = os.path.join(OUT, name)
    if os.path.isdir(dest) and os.listdir(dest):
        print("SKIP", name); continue
    meta = curl_json(f"https://api.github.com/repos/{repo}")
    branch = meta.get("default_branch","main")
    stars = meta.get("stargazers_count","?")
    url = f"https://codeload.github.com/{repo}/zip/refs/heads/{branch}"
    r = subprocess.run(["curl","-sL","-m","120","-o",os.path.join(OUT,name+".zip"),url], capture_output=True)
    zp = os.path.join(OUT,name+".zip")
    if not os.path.exists(zp) or os.path.getsize(zp) < 1000:
        print("FAIL_DL", name, os.path.getsize(zp) if os.path.exists(zp) else 0); continue
    try:
        with zipfile.ZipFile(zp) as z: z.extractall(OUT)
        inner = os.path.join(OUT, f"{name}-{branch}")
        if os.path.isdir(inner):
            if os.path.isdir(dest): shutil.rmtree(dest)
            os.rename(inner, dest)
        os.remove(zp)
        n_files = sum(len(fs) for _,_,fs in os.walk(dest))
        print(f"OK {name} ★{stars} branch={branch} files={n_files}")
    except Exception as e:
        print("FAIL_UNZIP", name, e)

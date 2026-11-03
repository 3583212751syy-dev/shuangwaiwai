# -*- coding: utf-8 -*-
import json, os, subprocess, zipfile, shutil
OUT = r"D:/ai-tools/github"
ADD = [
 "devendrajadhav2470/product_attribute_extraction_from_images",
 "bhomikchugh51-afk/amazon_ml_challenge",
 "savetree-1/multimodal-entity-extraction",
 "rohitdecodes/SpecForge",
 "Sudhanshu1304/table-transformer",
]
def curl_json(url):
    r = subprocess.run(["curl","-s","-m","25",url], capture_output=True)
    try: return json.loads(r.stdout)
    except: return {}
for repo in ADD:
    name = repo.split("/")[1]
    dest = os.path.join(OUT, name)
    if os.path.isdir(dest) and os.listdir(dest):
        print("SKIP", name); continue
    meta = curl_json(f"https://api.github.com/repos/{repo}")
    branch = meta.get("default_branch","main")
    stars = meta.get("stargazers_count","?")
    url = f"https://codeload.github.com/{repo}/zip/refs/heads/{branch}"
    zp = os.path.join(OUT,name+".zip")
    r = subprocess.run(["curl","-sL","-m","180","-o",zp,url], capture_output=True)
    if not os.path.exists(zp) or os.path.getsize(zp) < 1000:
        print("FAIL_DL", name, os.path.getsize(zp) if os.path.exists(zp) else 0); continue
    try:
        with zipfile.ZipFile(zp) as z: z.extractall(OUT)
        inner = os.path.join(OUT, f"{name}-{branch}")
        # some repos nest deeper
        if not os.path.isdir(inner):
            # find single top dir
            tops=[x for x in os.listdir(OUT) if os.path.isdir(os.path.join(OUT,x)) and x.startswith(name)]
            inner = os.path.join(OUT, tops[0]) if tops else None
        if inner and os.path.isdir(inner):
            if os.path.isdir(dest): shutil.rmtree(dest)
            os.rename(inner, dest)
        os.remove(zp)
        n = sum(len(fs) for _,_,fs in os.walk(dest))
        print(f"OK {name} \u2605{stars} files={n}")
    except Exception as e:
        print("FAIL_UNZIP", name, e)

import json,sys,time,urllib.request
port,label,out=sys.argv[1:4]; big=label.startswith("read")
filler=" ".join("The quick brown fox number %d jumps over the lazy dog."%i for i in range(900)) if big else ""
text=(filler+"\n\nIn one sentence: what animal jumps over what? Then write a 300-word story about a lighthouse keeper.") if big else "Write a 300-word story about a desert cactus."
body=json.dumps({"model":"x","messages":[{"role":"user","content":text}],"max_tokens":500,"temperature":0,"stream":False}).encode()
t=time.time()
try:
    r=json.load(urllib.request.urlopen(urllib.request.Request(f"http://localhost:{port}/v1/chat/completions",body,{"Content-Type":"application/json"}),timeout=900))
except Exception as e:
    print(label,"ERROR",e); sys.exit(1)
dt=time.time()-t; u=r.get("usage",{}); m=r["choices"][0]["message"]; txt=(m.get("content") or ""); th=(m.get("reasoning_content") or "")
open(f"{out}/{label}.txt","w").write(th+"\n----\n"+txt)
print(label,"sec",round(dt,1),"prompt",u.get("prompt_tokens"),"compl",u.get("completion_tokens"),"tok/s(wall)",round((u.get("completion_tokens") or 0)/dt,1))
print("  head:",(txt or th)[:220].replace("\n"," "))

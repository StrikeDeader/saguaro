import json,sys,time,urllib.request
port,label,n,mx=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4])
S="The quick brown fox number %d jumps over the lazy dog."
parts=[S%i for i in range(n)]
if n: parts.insert(n//2,"IMPORTANT: the secret vault code is PINEAPPLE-4471.")
text=(("Run %s. " % time.time())+" ".join(parts)+"\n\nWhat is the secret vault code? Answer with the code only.") if n else ("Write a 200-word story about a lighthouse keeper." if label!="warm" else "Name the capital of France in one word.")
body=json.dumps({"model":"x","messages":[{"role":"user","content":text}],"max_tokens":mx,"temperature":0,"stream":False,"chat_template_kwargs":{"enable_thinking":False}}).encode()
t=time.time()
try: r=json.load(urllib.request.urlopen(urllib.request.Request(f"http://localhost:{port}/v1/chat/completions",body,{"Content-Type":"application/json"}),timeout=3000))
except Exception as e: print(label,"ERROR",e); sys.exit(1)
dt=time.time()-t;u=r.get("usage",{});m=r["choices"][0]["message"];txt=(m.get("content") or "")or(m.get("reasoning_content") or "")
print(label,"sec",round(dt,1),"prompt",u.get("prompt_tokens"),"compl",u.get("completion_tokens"),"tok/s",round((u.get("completion_tokens") or 0)/dt,1),"| needle",("OK" if "4471" in txt else "MISS"),"| answer:",txt[:100].replace("\n"," "))

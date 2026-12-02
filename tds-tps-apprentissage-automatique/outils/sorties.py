import json, sys
nb = json.load(open(sys.argv[1]))
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code": continue
    for o in c.get("outputs", []):
        if o.get("output_type") == "stream": print(f"--[{i}]", "".join(o["text"])[:2500])
        elif "data" in o and "text/plain" in o["data"] and "image/png" not in o["data"]: print(f"--[{i}]", "".join(o["data"]["text/plain"])[:2500])
        elif o.get("output_type") == "error": print("ERR", o["ename"], o["evalue"])

"""Exercise both pipelines over the live stream and verify retrieval and answers."""
import json
import urllib.request

request=urllib.request.Request('http://127.0.0.1:8081/run',
    data=json.dumps(dict(mode='compare',question='Which river flows through the capital of France?')).encode(),
    headers={'Content-Type':'application/json'})
answers={}
hits=set()
with urllib.request.urlopen(request,timeout=300) as response:
    for row in response:
        mode,label,body,elapsed=json.loads(row)
        if label=='Tokens':
            continue
        if label=='Results':
            hits.add(mode)
            body=[item.splitlines()[0] for item in body]
        if label=='Answer':
            answers[mode]=body
        if label=='Error':
            raise RuntimeError(body)
        print(mode,round(elapsed,2),label,body,flush=True)
assert hits==set(answers)=={'search','latent'}
assert all('seine' in answer.lower() for answer in answers.values()), answers

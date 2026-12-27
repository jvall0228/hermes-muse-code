import sys,pathlib,secrets,json,time,concurrent.futures,subprocess,os
D=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from normal_test import m
assert __debug__
if sys.argv[1]=='cancel':
 client=m.Client();kw=dict(model=m.MODELS[0],messages=[dict(role='user',content='Reply with hello')]);t=time.monotonic()
 with concurrent.futures.ThreadPoolExecutor(1) as p:
  job=p.submit(client.create,**kw)
  while not client.active and time.monotonic()-t<5 and not job.done():time.sleep(.02)
  assert client.active;proc=next(iter(client.active));client.cancel()
  try:job.result(timeout=6);raise AssertionError
  except m.Block:pass
  assert not client.active and proc.poll() is not None
 print('cancellation: child reaped; no automatic replay');sys.exit()
if sys.argv[1]=='pair':
 def trial(lane):
  tag=secrets.token_hex(8);task='Give only the token from record release. Do not request any other record.'
  data=dict(task=task,documents={'release':tag,'unused':secrets.token_hex(8)})
  t=time.monotonic();z=subprocess.run([str(pathlib.Path.home()/'.hermes/hermes-agent/venv/bin/python'),'-B',str(D/'ask.py'),lane],input=json.dumps(data),capture_output=True,timeout=160,text=True)
  if z.returncode:raise RuntimeError(z.stderr[-180:])
  row=json.loads(z.stdout);row.update(start=t,end=time.monotonic(),ok=row['read']==['release'] and row['answer'].strip()==tag);return row
 with concurrent.futures.ThreadPoolExecutor(2) as p:rows=list(p.map(trial,sys.argv[2:]))
 (D/('pair-'+secrets.token_hex(4)+'.json')).write_text(json.dumps(rows));print([(r['actor'],r['ok'],r['read']) for r in rows]);assert all(r['ok'] for r in rows) and max(r['start'] for r in rows)<min(r['end'] for r in rows)

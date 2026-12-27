import sys,pathlib,secrets,json
D=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from normal_test import m
from tools.registry import registry
assert __debug__
def f(name,desc,params):return dict(type='function',function=dict(name=name,description=desc,parameters=dict(type='object',properties=params,required=list(params),additionalProperties=False)))
if sys.argv[1]=='offline':
 defs=registry.get_definitions(set(registry.get_all_tool_names()),quiet=True);failed=[]
 for tool in defs:
  try:m.catalog([tool],None)
  except Exception as e:failed.append([tool['function']['name'],str(e)[:70]])
 print(len(defs),len(m.encode(defs)),failed[:10]);sys.exit()
client=m.Client();model=m.MODELS[int(sys.argv[1])];out={};tok=secrets.token_hex(5)
def call(msg,**kwargs):return client.create(model=model,messages=msg,**kwargs).choices[0].message
history=[dict(role='system',content='Keep responses concise.'),dict(role='user',content='Remember the batch identifier '+tok),dict(role='assistant',content='Noted.'),dict(role='user',content='Output JSON with only the batch identifier under batch.')]
schema=dict(type='object',properties={'batch':{'type':'string'}},required=['batch'],additionalProperties=False)
tools=[f('quote_shipment','Propose a shipping quote',dict(zone={'type':'string','enum':['west','east']},units={'type':'integer','minimum':1},options={'type':'object','properties':{'insured':{'type':'boolean'}},'required':['insured'],'additionalProperties':False})),f('check_order','Find order',dict(order={'type':'string'}))]
for k in ['history','selection','forced']:
 try:
  if k=='history':
   a=call(history,tools=tools,tool_choice='none',response_format=dict(type='json_schema',json_schema=dict(name='batch',strict=True,schema=schema)))
   out[k]=not a.tool_calls and json.loads(a.content)=={'batch':tok}
  else:
   forced=k=='forced';task='Check order '+tok if forced else 'Request an insured shipping quote for 17 units to the west zone.'
   choice=dict(type='function',function=dict(name='check_order')) if forced else 'auto'
   a=call([dict(role='user',content=task)],tools=tools,tool_choice=choice);t=a.tool_calls[0].function
   out[k]=len(a.tool_calls)==1 and t.name==('check_order' if forced else 'quote_shipment') and json.loads(t.arguments)==({'order':tok} if forced else dict(zone='west',units=17,options={'insured':True}))
 except Exception as e:out[k]=type(e).__name__+': '+str(e)[:80]
client.close();print(model,out);(D/('cap-'+model+'-'+secrets.token_hex(3)+'.json')).write_text(json.dumps(out));assert all(x is True for x in out.values())

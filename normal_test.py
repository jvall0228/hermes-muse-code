import sys,pathlib,unittest,json
D=pathlib.Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(pathlib.Path.home()/'.hermes/hermes-agent')]
import hermes_bootstrap
from run_agent import AIAgent
import muse_code as m
class Normal(unittest.TestCase):
 def test_contract(self):
  tool=dict(type='function',function=dict(name='lookup',parameters=dict(type='object',properties={'key':{'type':'string'}},required=['key'])))
  menu=m.catalog([tool],None);self.assertEqual(m.decode(json.dumps(dict(kind='lookup',answer='{"key":"x"}')),menu)[1],{'key':'x'})
  for arg in ['{}','{"key":1}','{"key":"x","extra":1}','{"key":"x","key":"y"}']:
   with self.assertRaises(m.Block):m.decode(json.dumps(dict(kind='lookup',answer=arg)),menu)
  self.assertEqual(m.catalog([tool],'none'),{})
  with self.assertRaises(m.Block):m.catalog([tool,tool],None)
  with self.assertRaises(m.Block):m.catalog([dict(type='function',function=dict(name='bad',parameters={'type':'object','properties':{'x':{'$ref':'https://invalid.example'}}}))],None)
 def test_history(self):
  u=dict(role='user',content='go');a=dict(role='assistant',content=None,tool_calls=[dict(type='function',id='a',function=dict(name='lookup',arguments='{}'))]);r=dict(role='tool',content='done',tool_call_id='a')
  m.validate([u,a,r,u]);m.validate([u,dict(role='assistant',content='answer'),u])
  for msgs in [[],[u,r],[u,a],[u,a,r,r],[u,a,r,a,r],[u,a,dict(r,tool_call_id='b')]]:
   with self.assertRaises(m.Block):m.validate(msgs)
if __name__=='__main__':unittest.main()

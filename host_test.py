import sys,pathlib,tempfile,unittest,concurrent.futures,threading,sqlite3
D=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from normal_test import m,Normal
from host import Documents
class Host(unittest.TestCase):
 def test_ledger(self):
  with tempfile.TemporaryDirectory(dir=D) as td:
   root=pathlib.Path(td);g=Documents(root,'check',{'plan':'One | two\nNext','cost':'30'})
   cid='call_'+'1'*32
   self.assertRaises(m.Block,g.issue,'../plan',cid)
   def race(i):
    try:return g.issue('plan',cid)
    except m.Block:return None
   with concurrent.futures.ThreadPoolExecutor(8) as p:accepted=[x for x in p.map(race,range(16)) if x]
   self.assertEqual(len(accepted),1);self.assertEqual(accepted[0].id,cid)
   self.assertEqual(g.read(accepted[0]),'One | two\nNext');self.assertRaises(m.Block,g.read,accepted[0])
   self.assertRaises(m.Block,g.issue,'cost',cid)
   c=g.issue('cost','call_'+'2'*32);g.revoke();self.assertRaises(m.Block,g.read,c)
 def test_foreign(self):
  with tempfile.TemporaryDirectory(dir=D) as td:
   a=pathlib.Path(td);b=a/'b';b.mkdir()
   x=Documents(a,'check',{'plan':'ok'});y=Documents(b,'check',{'plan':'no'})
   c=x.issue('plan','call_'+'a'*32);self.assertRaises(m.Block,y.read,c)
   (a/'plan.txt').unlink();(a/'plan.txt').symlink_to(b/'plan.txt');self.assertRaises(m.Block,x.read,c)
   self.assertRaises(m.Block,x.read,c)
if __name__=='__main__':unittest.main()

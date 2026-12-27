"""One-shot capability ledger for the optional standalone document runner only."""
import hashlib,json,secrets,sqlite3,re
from contextlib import contextmanager,closing
from types import SimpleNamespace as NS
from muse_moa import require,loads,Block

def digest(text):return hashlib.sha256(text.encode()).hexdigest()

class Scope:

    def __init__(self,root,names):
        self.sid=secrets.token_hex(16)
        self.db=root/(self.sid+'.sqlite')
        self.names=tuple(names)
        require(set(names)<=set(self.args),'bad grant')
        with self.tx() as db:
            db.execute('create table calls(id text primary key,name text unique,state text,hash text)')
            db.execute('create table grant_status(active integer)')
            db.execute('insert into grant_status values(1)')

    @contextmanager
    def tx(self):
        with closing(sqlite3.connect(self.db)) as db,db:
            db.execute('begin immediate')
            yield db

    def revoke(self):
        with self.tx() as db:db.execute('update grant_status set active=0')

    def remaining(self,db):
        require(db.execute('select active from grant_status').fetchone()==(1,),'revoked')
        used=db.execute('select name,state from calls').fetchall()
        require(all(s=='done' for n,s in used),'pending')
        return tuple(n for n in self.names if (n,'done') not in used)

    def issue(self,name,cid):
        require(type(cid) is str and re.fullmatch('call_[a-f0-9]{32}',cid),'bad id')
        with self.tx() as db:
            require(name in self.remaining(db),'not granted')
            require(not db.execute('select 1 from calls where id=?',(cid,)).fetchone(),'reused id')
            db.execute("insert into calls values(?,?,'issued',NULL)",(cid,name))
        return NS(type='function',id=cid,function=NS(name=name,arguments=json.dumps(self.args[name])))

    def transition(self,c,old,new,result=None):
        name=c.function.name
        require(c.type=='function' and name in self.names and loads(c.function.arguments)==self.args[name],'invalid call')
        with self.tx() as db:
            require(db.execute('select active from grant_status').fetchone()==(1,),'revoked')
            require(db.execute('update calls set state=?,hash=? where id=? and name=? and state=?',
                    (new,result,c.id,name,old)).rowcount==1,'stale or foreign')
        return name

    def claim(self,c):return self.transition(c,'issued','claimed')
    def finish(self,c,raw):self.transition(c,'claimed','done',digest(raw))

    def check(self,messages):
        require(type(messages) is list and messages and all(type(m) is dict for m in messages),'invalid transcript')
        if getattr(self,'guidance',None) and len(messages)>1 and messages[-1]=={'role':'user','content':self.guidance}:
            messages=messages[:-1]
        users=[i for i,m in enumerate(messages) if m.get('role')=='user']
        require(len(users)==1 and all(m.get('role')=='system' for m in messages[:users[0]]),'one user turn required')
        task=messages[users[0]].get('content')
        require(isinstance(task,str) and task.strip(),'empty task')
        observed=[];pending=None
        for m in messages:
            require(m.get('role') in ('user','system','assistant','tool') and isinstance(m.get('content') or '',str),'text only')
            if pending:
                cid,name=pending
                require(m['role']=='tool' and m.get('tool_call_id')==cid and not m.get('tool_calls'),'receipt id')
                observed.append((cid,name,digest(m['content'])));pending=None
            elif m.get('tool_calls'):
                require(m['role']=='assistant' and len(m['tool_calls'])==1,'one request')
                c=m['tool_calls'][0];f=c['function'];name=f['name']
                require(c['type']=='function' and name in self.names and loads(f['arguments'])==self.args[name],'wrong args')
                pending=c['id'],name
            else:require(m['role']!='tool','orphan')
        with self.tx() as db:
            require(not pending and observed==db.execute('select id,name,hash from calls order by rowid').fetchall(),'history mismatch')
            return self.remaining(db)



class Documents(Scope):
    """One host-created snapshot per label. No model-supplied paths."""
    def __init__(self,root,task,docs):
        import re
        require(type(task) is str and task.strip() and len(task.encode())<=6000,'invalid task')
        require(type(docs) is dict and len(docs)<=4,'up to four records')
        self.args={};self.task=task
        self.docs=dict(docs)
        for label,text in docs.items():
            require(type(label) is str and re.fullmatch('[a-z][a-z0-9_]{0,23}',label) and label not in ('final','fixture','read_file','terminal','write_file'),'bad label')
            require(type(text) is str and text.strip() and len(text.encode())<=6000 and len(text.splitlines())<=120 and not any(ord(c)<32 and c not in '\n\t' for c in text),'invalid record')
            self.args[label]={}
            path=root/(label+'.txt')
            with path.open('x',encoding='utf-8') as f:f.write(text)
        super().__init__(root,tuple(docs))

    def check(self,messages):
        remaining=super().check(messages)
        require(next(m['content'] for m in messages if m['role']=='user')==self.task,'task changed')
        return remaining

    def read(self,c):
        from tools.calls import handle_function_call
        name=self.claim(c)
        path=self.db.parent/(name+'.txt')
        require(not path.is_symlink() and path.is_file() and path.stat().st_nlink==1 and path.resolve().parent==self.db.parent,'unsafe snapshot')
        data=loads(handle_function_call('read_file',{'path':str(path),'limit':125},session_id=self.sid,turn_id=self.sid,tool_call_id=c.id,enabled_tools=['read_file']))
        require(type(data) is dict and not data.get('error') and type(data.get('content')) is str,'read rejected')
        lines=data['content'].splitlines()
        require(all('|' in s and s.partition('|')[0].strip()==str(i) for i,s in enumerate(lines,1)),'invalid read framing')
        text='\n'.join(s.partition('|')[2] for s in lines)
        require(text==self.docs[name].removesuffix('\n'),'incomplete or altered read')
        self.finish(c,json.dumps({name:text}))
        return text

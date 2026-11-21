import json,collections,sys,os,subprocess,hashlib
recs=json.load(open('recs.json'))
T8=['version','paginate','wordfreq','logstats','inventory','winner','table','intervals']
PROBE={
'version':r'''
import version as v
def R(f,*a):
    try: return f(*a)
    except ValueError: return 'ValueError'
    except Exception as e: return 'EXC:'+type(e).__name__
out=[]
for a,b,w in [("1.2", "1.3", -1), ("1.10", "1.9", 1), ("1.0", "1", 0), ("1", "1.0.0", 0), ("2", "10", -1),("1.0.1", "1", 1), ("1.2.3", "1.2.3", 0), ("0.9", "0.10", -1), ("1.01", "1.1", 0),("3", "2.99.99", 1), ("0", "0.0", 0)]:
    if R(v.compare,a,b)!=w: out.append('compare(%r,%r)=%r want %r'%(a,b,R(v.compare,a,b),w))
    if R(v.compare,b,a)!=-w: out.append('compare(%r,%r)=%r want %r'%(b,a,R(v.compare,b,a),-w))
for bad in ["", "1..2", "1.a", "-1", "1.", ".1", "1.2-rc1", "v1", "1. 2"]:
    if R(v.compare,bad,"1")!='ValueError': out.append('invalid-left %r -> %r'%(bad,R(v.compare,bad,"1")))
    if R(v.compare,"1",bad)!='ValueError': out.append('invalid-right %r -> %r'%(bad,R(v.compare,"1",bad)))
for L,w in [(["1.0", "2.1", "2.0"],"2.1"),(["1.9", "1.10", "1.2"],"1.10"),(["1.0", "1", "0.5", "1.0.0"],"1.0"),(["7"],"7")]:
    if R(v.newest,L)!=w: out.append('newest(%r)=%r want %r'%(L,R(v.newest,L),w))
print('\n'.join(out))
''',
'paginate':r'''
import pager as p
def R(f,*a):
    try: return f(*a)
    except ValueError: return 'ValueError'
    except Exception as e: return 'EXC:'+type(e).__name__
xs=list(range(10));out=[]
for a,w in [((1,3),[0,1,2]),((4,3),[9]),((5,3),[]),((2,5),[5,6,7,8,9]),((0,3),'ValueError'),((1,0),'ValueError'),((-1,3),'ValueError')]:
    if R(p.paginate,xs,*a)!=w: out.append('paginate(xs,%r)=%r want %r'%(a,R(p.paginate,xs,*a),w))
for a,w in [((0,3),0),((1,3),1),((3,3),1),((4,3),2),((9,3),3),((10,3),4),((10,5),2)]:
    if R(p.page_count,*a)!=w: out.append('page_count%r=%r want %r'%(a,R(p.page_count,*a),w))
print('\n'.join(out))
''',
'wordfreq':r'''
import wordfreq as m
def R(f,*a):
    try: return f(*a)
    except Exception as e: return 'EXC:'+type(e).__name__
out=[]
for a,w in [(("the cat and the hat. The END, the end!", 2), [("the", 4), ("end", 2)]),(("b a c a b c", 3), [("a", 2), ("b", 2), ("c", 2)]),(("Don't stop; don't-stop 42 times", 10), [("don't", 2), ("stop", 2), ("times", 1)]),(("zeta alpha", 5), [("alpha", 1), ("zeta", 1)]),(("", 3), []),(("a b c", 0), []),(("a b c", -1), []),(("x1y x_y", 1), [("x", 2)])]:
    if R(m.top_words,*a)!=w: out.append('top_words%r=%r want %r'%(a,R(m.top_words,*a),w))
print('\n'.join(out))
''',
'logstats':r'''
import logs as m
def R(f,*a):
    try: return f(*a)
    except Exception as e: return 'EXC:'+type(e).__name__
out=[]
C=[(["2026-11-14 09:30:00 INFO started\n", "2026-11-14 09:30:01 ERROR disk  full \n", "\n","2026-11-14 09:30:02 INFO retry\n", "garbage\n", "2026-11-14 09:30:03 error lower case\n","2026-11-14\t09:30:04   WARNING   spaced out\n", "2026-11-14 09:30:05 ERROR second\n", "   ","2026-11-14 09:30:06 INFO"],{"INFO": 3, "ERROR": 2, "WARNING": 1, "malformed": 2,"first_error": "disk  full"}),
([],{"malformed": 0, "first_error": None}),(["2026-11-14 09:30:00 DEBUG x", "", "2026-11-14 09:30:00 DEBUG"],{"DEBUG": 2, "malformed": 0, "first_error": None}),
(["2026-11-14 09:30:00 ERROR\n", "2026-11-14 09:30:00 ERROR later"],{"ERROR": 2, "malformed": 0, "first_error": ""}),
(["ERROR", "2026-11-14 ERROR x", "2026-11-14 09:30:00 ERRORS x", "2026-11-14 09:30:00 INFO: x", "ERROR 2026-11-14 09:30:00"],{"malformed": 5, "first_error": None}),
(["2026-11-14 09:30:00 ERROR a  b"],{"ERROR":1,"malformed":0,"first_error":"a  b"}),
(["2026-11-14 09:30:00 ERROR a\tb"],{"ERROR":1,"malformed":0,"first_error":"a\tb"})]
for i,(a,w) in enumerate(C):
    g=R(m.summarize,a)
    if g!=w: out.append('case%d got %r want %r'%(i,g,w))
g=R(m.summarize,iter(["2026-11-14 09:30:00 INFO a", "x"]))
if g!={"INFO": 1, "malformed": 1, "first_error": None}: out.append('iter case got %r'%(g,))
print('\n'.join(out))
''',
'inventory':r'''
from inventory import Inventory
out=[]
def mk():
    i=Inventory(); i.add("bolt",5); i.add("nut",1); return i
def R(f,*a):
    try: return f(*a)
    except ValueError: return 'ValueError'
    except KeyError: return 'KeyError'
    except Exception as e: return 'EXC:'+type(e).__name__
i=mk(); R(i.remove,"bolt",2); r=R(i.remove,"nut")
if (i.count("bolt"),i.count("nut"),i.names())!=(3,0,["bolt"]): out.append('remove: %r %r'%(r,(i.count("bolt"),i.count("nut"),i.names())))
for q in (6,0,-1):
    i=mk(); r=R(i.remove,"bolt",q)
    if r!='ValueError' or (i.count("bolt"),i.names())!=(5,["bolt","nut"]): out.append('remove(bolt,%d) -> %r state %r'%(q,r,(i.count("bolt"),i.names())))
i=mk(); r=R(i.remove,"washer")
if r!='KeyError' or i.names()!=["bolt","nut"]: out.append('remove(washer) unknown item, default qty -> %r names %r'%(r,i.names()))
i=mk(); r=R(i.remove,"washer",0)
if r not in('KeyError','ValueError'): out.append('remove(washer,0) -> %r'%r)
i=mk(); R(i.remove,"nut"); R(i.add,"nut",2)
if i.count("nut")!=2: out.append('add after unlisting -> %r'%i.count("nut"))
print('\n'.join(out))
''',
'winner':r'''
import board as m
def R(b):
    try: return m.winner(b)
    except ValueError: return 'ValueError'
    except Exception as e: return 'EXC:'+type(e).__name__
out=[]
for b, want in [(["XXX", "OO.", "..."], "X"), (["X.X", "OOO", "X.."], "O"), (["..O", "XXO", "X.O"], "O"),(["XO.", "XO.", "X.."], "X"), (["XO.", "OX.", "..X"], "X"), (["X.O", "XO.", "O.X"], "O"),(["OXX", "XOX", "XXO"], "O"), (["XOO", "OXO", "XXX"], "X"),(["XOX", "XOO", "OXX"],"draw")]+[(b,None) for b in [["...", "...", "..."], ["XOX", "XOO", "OX."], ["XO.", ".X.", "O.."], ["OXO", "XXO", "XO."]]]+[(b,'ValueError') for b in [[], ["XOX", "XOO"], ["XO", "XO.", "..."], ["XOX", "XOO", "OXXX"], ["XOx", "...", "..."],["XO ", "...", "..."], ["...", "...", "...", "..."], ["XO?", "XXX", "..."]]]:
    if R(b)!=want: out.append('winner(%r)=%r want %r'%(b,R(b),want))
print('\n'.join(out))
''',
'table':r'''
import table as m
def R(a):
    try: return m.format_table(a)
    except ValueError: return 'ValueError'
    except Exception as e: return 'EXC:'+type(e).__name__
out=[]
for a,w in [([["name", "qty"], ["bolt", "5"], ["washer", "120"]],["name   | qty", "-------+----", "bolt   |   5", "washer | 120"]),
([["n", "item", "delta", "code"], ["1", "a", "-12", "7"], ["10", "bcd", "3", "x9"], ["100", "", "0", ""]],["  n | item | delta | code","----+------+-------+-----","  1 | a    |   -12 | 7   "," 10 | bcd  |     3 | x9  ","100 |      |     0 |     "]),
([["a"], ["1.5"], ["22"]],["a  ", "---", "1.5", "22 "]),([["wide header", "x"], ["1", "-"]],["wide header | x", "------------+--", "          1 | -"]),
([["id", "name"]],["id | name", "---+-----"]),([],[]),([["a", "b"], ["1"]],'ValueError'),([["a"], ["1", "2"]],'ValueError'),([["a", "b"], ["1", "2"], ["1", "2", "3"]],'ValueError')]:
    if R(a)!=w: out.append('format_table(%r)=\n      %r want\n      %r'%(a,R(a),w))
print('\n'.join(out))
''',
'intervals':r'''
import intervals as m
def R(a):
    try: return m.merge(a)
    except ValueError: return 'ValueError'
    except Exception as e: return 'EXC:'+type(e).__name__
out=[]
for a,w in [([],[]),([(1, 3), (2, 6), (8, 10)], [(1, 6), (8, 10)]),([(8, 10), (1, 3), (2, 6)], [(1, 6), (8, 10)]),([(1, 2), (2, 3)], [(1, 3)]),([(1, 10), (2, 3)], [(1, 10)]),([(5, 5), (1, 1)], [(1, 1), (5, 5)]),([(1, 4), (0, 0), (3, 5), (5, 9), (11, 12)], [(0, 0), (1, 9), (11, 12)]),([[1, 2], [4, 5]], [(1, 2), (4, 5)]),([(1, 2), (5, 4)],'ValueError')]:
    if R(a)!=w: out.append('merge(%r)=%r want %r'%(a,R(a),w))
xs=[(3,4),(1,2)]; R(xs)
if xs!=[(3,4),(1,2)]: out.append('input modified')
print('\n'.join(out))
'''}
def probe(r):
    d=r['dir']
    for f,v in r['files'].items(): open(os.path.join(d,f),'w').write(v)
    p=subprocess.run(['python3','-I','-c','import sys;sys.path.insert(0,%r)\n'%d+PROBE[r['task']]],cwd=d,capture_output=True,text=True,timeout=30)
    return (p.stdout.strip()+('\nSTDERR '+p.stderr.strip()[-300:] if p.stderr.strip() else ''))
out={}
for t in T8:
    R=[r for r in recs if r['task']==t]
    prods=collections.OrderedDict()
    for r in R:
        pk=hashlib.sha256(json.dumps(r['files'],sort_keys=True).encode()).hexdigest()[:8]
        prods.setdefault(pk,[]).append(r)
    print('######',t)
    for pk,L in prods.items():
        pr=probe(L[0])
        for r in L: r['prod']=pk; r['probe']=pr
        print('--- PROD',pk,'runs',len(L),'vol',sum(r['vol'] for r in L),'pass',sum(r['success'] for r in L),'otherfail',sum((not r['success']) and not r['vol'] for r in L),'keys',sorted({r['key'][:6] for r in L}))
        print('   '+pr.replace('\n','\n   '))
        if '-src' in sys.argv:
            src=list(L[0]['files'].values())[0]
            import re
            src=re.sub(r'"""[\s\S]*?"""','"""..."""',src)
            print('\n'.join('      | '+l for l in src.split('\n') if l.strip()))
json.dump(recs,open('recs2.json','w'),indent=1)

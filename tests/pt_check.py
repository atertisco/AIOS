import re,random,subprocess
W=r' \t\n\r\x0b\x0c'; L=r'A-Za-z\x80-\xff'
pat=re.compile(rb"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\nA-Za-z0-9\x80-\xff]?["+L.encode()+rb"]+|[0-9]| ?[^"+W.encode()+rb"A-Za-z0-9\x80-\xff]+[\r\n]*|["+W.encode()+rb"]*[\r\n]+|["+W.encode()+rb"]+(?![^"+W.encode()+rb"])|["+W.encode()+rb"]+")
alpha=b"abXY'sStTmMdDrReEvVlL012 \t\n\r\x0b\x0c.,!?-_()\"\xc3\xa9\xe4\xb8\xad"
random.seed(5); cases=[bytes(random.choice(alpha) for _ in range(random.randint(1,30))) for _ in range(20000)]
cases+= [b"Hello, world 123",b"don't  stop\n\n  x",b"a \n b",b"  \n",b"x   ",b" ?!\n\nfoo",b"I've been",b"it'LL"]
inp="\n".join(c.hex() for c in cases)+"\n"
out=subprocess.run(["/tmp/pt_test"],input=inp.encode(),capture_output=True).stdout.decode().split("\n")
bad=0
for c,o in zip(cases,out):
    exp=[len(m.group()) for m in pat.finditer(c) if m.group()]
    got=[int(x) for x in o.split()]
    if exp!=got:
        bad+=1
        if bad<=8: print("MISMATCH",c,exp,got)
print("mismatches:",bad,"of",len(cases))

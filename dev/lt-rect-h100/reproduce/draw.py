import hashlib
x=hashlib.sha256(open("tbr","rb").read()).hexdigest()
print(x)
for m in (656,688,896):
    print(m,*min((hashlib.sha256(f"{x}/{n}".encode()).hexdigest(),n) for n in range(m-15,m+1) if n not in (648,655,678,680,681,889,893)))
